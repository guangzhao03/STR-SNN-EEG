import os
import csv
import argparse
import numpy as np
import matplotlib.pyplot as plt


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--firing_rate_csv", type=str, required=True,
                    help="e.g. ./seed_kprate/firing_rate_keep_rate_seed.csv")

    ap.add_argument("--out_csv", type=str, default=None)
    ap.add_argument("--out_fig_prefix", type=str, default=None)

    ap.add_argument("--task", type=str, default="seed")
    ap.add_argument("--mode", type=str, default="3sessions")

    # ===== model hyper: match your current SEED model.py =====
    ap.add_argument("--window_size", type=int, default=16)
    ap.add_argument("--patch_kernel", type=int, default=4)
    ap.add_argument("--patch_stride", type=int, default=2)
    ap.add_argument("--patch_pad", type=int, default=1)

    ap.add_argument("--T", type=int, default=2)
    ap.add_argument("--depth", type=int, default=1)
    ap.add_argument("--embed_dim", type=int, default=64)
    ap.add_argument("--num_heads", type=int, default=2)
    ap.add_argument("--mlp_ratio", type=float, default=4.0)

    ap.add_argument("--include_attn_dot", action="store_true")
    ap.add_argument("--no_include_attn_dot", action="store_true")
    return ap.parse_args()


def compute_num_tokens(window_size, k, s, p):
    return (window_size + 2 * p - k) // s + 1


def read_firing_csv(path):
    """
    expect columns:
    keep_rate,firing_rate_mean_pct,firing_rate_std_pct,firing_rate_sem_pct,n_subjects

    compatible minimal columns:
    keep_rate,firing_rate_mean_pct
    """
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            kr = float(r["keep_rate"])
            fr_mean = float(r["firing_rate_mean_pct"]) / 100.0
            fr_std = float(r.get("firing_rate_std_pct", 0.0)) / 100.0
            fr_sem = float(r.get("firing_rate_sem_pct", 0.0)) / 100.0
            n = int(r.get("n_subjects", 0) or 0)
            rows.append((kr, fr_mean, fr_std, fr_sem, n))
    rows.sort(key=lambda x: x[0])
    return rows


def estimate_sops_per_sample(
    kr, fr, *,
    N_base, T, depth, dim, heads, mlp_ratio, include_attn_dot
):
    """
    Same analytic SOPs definition as your DEAP script.

    Assumptions:
      - spike is binary
      - weight*spike -> conditional add
      - expected active inputs in dim-vector: fr * dim
      - kept tokens: N = round(N_base * kr)

    Per block:
      1) Q,K,V linear
      2) proj linear
      3) MLP fc1
      4) MLP fc2
      5) optional q@k^T dot-product term
    """
    N = int(round(N_base * float(kr)))
    N = max(1, min(N, N_base))

    hidden = int(dim * mlp_ratio)

    # O(N) terms
    per_token_linear = fr * (
        3 * dim * dim +      # Q,K,V
        1 * dim * dim +      # proj
        dim * hidden +       # fc1
        hidden * dim         # fc2
    )
    sops_linear = depth * T * (N * per_token_linear)

    # O(N^2) attention dot-product
    sops_attn_dot = 0.0
    if include_attn_dot:
        sops_attn_dot = depth * T * ((fr * fr) * (N * N) * dim)

    total = sops_linear + sops_attn_dot
    return total, sops_linear, sops_attn_dot, N


def main():
    args = parse_args()
    include_attn_dot = args.include_attn_dot and (not args.no_include_attn_dot)

    N_base = compute_num_tokens(
        args.window_size,
        args.patch_kernel,
        args.patch_stride,
        args.patch_pad
    )

    rows = read_firing_csv(args.firing_rate_csv)
    keep_rates = np.array([r[0] for r in rows], dtype=np.float64)
    fr_means = np.array([r[1] for r in rows], dtype=np.float64)

    totals, linears, attns, Ns = [], [], [], []
    for kr, fr in zip(keep_rates, fr_means):
        total, s_lin, s_attn, N = estimate_sops_per_sample(
            kr, fr,
            N_base=N_base,
            T=args.T,
            depth=args.depth,
            dim=args.embed_dim,
            heads=args.num_heads,
            mlp_ratio=args.mlp_ratio,
            include_attn_dot=include_attn_dot
        )
        totals.append(total)
        linears.append(s_lin)
        attns.append(s_attn)
        Ns.append(N)

    totals = np.array(totals, dtype=np.float64)
    linears = np.array(linears, dtype=np.float64)
    attns = np.array(attns, dtype=np.float64)
    Ns = np.array(Ns, dtype=np.int64)

    ref_idx = np.where(np.abs(keep_rates - 1.0) < 1e-9)[0]
    ref = totals[ref_idx[0]] if len(ref_idx) else totals.max()
    rel = totals / (ref + 1e-12)

    if args.out_csv is None:
        base = os.path.dirname(args.firing_rate_csv) or "."
        args.out_csv = os.path.join(base, f"sops_keep_rate_{args.task}_{args.mode}.csv")

    if args.out_fig_prefix is None:
        base = os.path.dirname(args.firing_rate_csv) or "."
        tag = "withAttnDot" if include_attn_dot else "noAttnDot"
        args.out_fig_prefix = os.path.join(base, f"sops_curve_{args.task}_{args.mode}_{tag}")

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "keep_rate",
            "tokens_N",
            "firing_rate_mean_pct",
            "sops_total",
            "sops_total_k",
            "sops_total_m",
            "sops_linear",
            "sops_attn_dot",
            "sops_total_rel_to_kr1"
        ])
        for kr, N, fr, tot, lin, ad, rr in zip(keep_rates, Ns, fr_means, totals, linears, attns, rel):
            w.writerow([
                kr,
                int(N),
                fr * 100.0,
                float(tot),
                float(tot / 1e3),
                float(tot / 1e6),
                float(lin),
                float(ad),
                float(rr)
            ])

    # absolute plot
    plt.figure()
    plt.plot(keep_rates, totals, marker="o", label="Total SOPs")
    plt.plot(keep_rates, linears, marker="o", linestyle="--", label="Linear/MLP SOPs")
    if include_attn_dot:
        plt.plot(keep_rates, attns, marker="o", linestyle="--", label="Attn dot SOPs")
    plt.xlabel("keep_rate")
    plt.ylabel("Estimated SOPs (ACs) per sample")
    plt.title(f"SOPs vs keep_rate ({args.task}, {args.mode})")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out_fig_prefix + ".pdf")
    plt.savefig(args.out_fig_prefix + ".svg")

    # relative plot
    plt.figure()
    plt.plot(keep_rates, rel, marker="o")
    plt.xlabel("keep_rate")
    plt.ylabel("SOPs / SOPs(keep_rate=1.0)")
    plt.title(f"Relative SOPs drop ({args.task}, {args.mode})")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(args.out_fig_prefix + "_relative.pdf")
    plt.savefig(args.out_fig_prefix + "_relative.svg")

    print("N_base =", N_base, "| include_attn_dot =", include_attn_dot)
    print("Saved CSV:", args.out_csv)
    print("Saved FIG:", args.out_fig_prefix + ".pdf/.svg (+_relative)")
    print("\nSummary:")
    for kr, N, fr, tot, rr in zip(keep_rates, Ns, fr_means, totals, rel):
        print(f"  kr={kr:<4} N={N:<2d} fr={fr*100:5.2f}% | SOPs={tot:,.0f} | rel={rr:.4f}")


if __name__ == "__main__":
    main()