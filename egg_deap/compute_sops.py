import os, csv, argparse
import numpy as np
import matplotlib.pyplot as plt


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--firing_rate_csv", type=str, required=True,
                    help="e.g. ./kprate/firing_rate_keep_rate_valence_meanpool.csv")
    ap.add_argument("--out_csv", type=str, default=None,
                    help="default auto under ./kprate/")
    ap.add_argument("--out_fig_prefix", type=str, default=None,
                    help="default auto under ./kprate/")
    ap.add_argument("--label", type=str, default="valence", choices=["valence","arousal"])
    ap.add_argument("--mode", type=str, default="meanpool")

    # ====== model hyper (match your current model.py defaults) ======
    ap.add_argument("--window_size", type=int, default=128)
    ap.add_argument("--patch_kernel", type=int, default=8)
    ap.add_argument("--patch_stride", type=int, default=4)
    ap.add_argument("--patch_pad", type=int, default=2)

    ap.add_argument("--T", type=int, default=2)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--embed_dim", type=int, default=128)
    ap.add_argument("--num_heads", type=int, default=4)
    ap.add_argument("--mlp_ratio", type=float, default=4.0)

    # ====== whether to include attention dot-product term (O(N^2)) ======
    ap.add_argument("--include_attn_dot", action="store_true",
                    help="include q@k^T dot-product as SOPs (binary-spike expected additions)")
    ap.add_argument("--no_include_attn_dot", action="store_true")

    return ap.parse_args()


def compute_num_tokens(window_size, k, s, p):
    # your model: N = (L + 2p - k) // s + 1
    return (window_size + 2*p - k) // s + 1


def read_firing_csv(path):
    """
    expect columns (from your measure_firing_rate upgraded script):
    keep_rate,firing_rate_mean_pct,firing_rate_std_pct,firing_rate_sem_pct,n_subjects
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


def estimate_sops_per_sample(kr, fr, *, N_base, T, depth, dim, heads, mlp_ratio, include_attn_dot):
    """
    SOPs (ACs) approximation for spiking transformer, per sample.
    Assumptions:
      - spikes are binary; weight*spike becomes conditional add => count as ACs
      - linear layers: ACs ≈ (#active input spikes) * out_features
      - expected #active input spikes in a vector dim is fr * dim
      - tokens kept: N = round(N_base * kr), at least 1

    Components per block:
      1) Q,K,V linear: 3 * [ fr*dim (active inputs) * dim (outputs) ] per token
      2) proj linear: 1 * [ fr*dim * dim ] per token
      3) MLP fc1: [ fr*dim * hidden ] per token, hidden = dim*mlp_ratio
      4) MLP fc2: [ fr*hidden * dim ] per token  (approx fr same)
      5) Attention dot-product q@k^T (optional): expected ACs ≈ fr^2 * dim per (query,key) pair
         total pairs N^2 => fr^2 * N^2 * dim per block per timestep
    """
    N = int(round(N_base * float(kr)))
    N = max(1, min(N, N_base))

    hidden = int(dim * mlp_ratio)

    # token-linear terms (O(N))
    per_token_linear = fr * (3*dim*dim + 1*dim*dim + dim*hidden + hidden*dim)  # = fr*(4*dim^2 +2*dim*hidden)
    sops_linear = depth * T * (N * per_token_linear)

    # attention dot-product (O(N^2))  -- optional
    sops_attn_dot = 0.0
    if include_attn_dot:
        # per (q,k) pair ACs ~ fr^2 * dim  (since dim = heads * d)
        sops_attn_dot = depth * T * ( (fr*fr) * (N*N) * dim )

    total = sops_linear + sops_attn_dot
    return total, sops_linear, sops_attn_dot, N


def main():
    args = parse_args()

    include_attn_dot = args.include_attn_dot and (not args.no_include_attn_dot)

    N_base = compute_num_tokens(args.window_size, args.patch_kernel, args.patch_stride, args.patch_pad)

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

    # normalize to kr=1.0 if exists
    ref_idx = np.where(np.abs(keep_rates - 1.0) < 1e-9)[0]
    ref = totals[ref_idx[0]] if len(ref_idx) else totals.max()
    rel = totals / (ref + 1e-12)

    if args.out_csv is None:
        base = os.path.dirname(args.firing_rate_csv) or "."
        args.out_csv = os.path.join(base, f"sops_keep_rate_{args.label}_{args.mode}.csv")

    if args.out_fig_prefix is None:
        base = os.path.dirname(args.firing_rate_csv) or "."
        tag = "withAttnDot" if include_attn_dot else "noAttnDot"
        args.out_fig_prefix = os.path.join(base, f"sops_curve_{args.label}_{args.mode}_{tag}")

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    # save csv
    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["keep_rate", "tokens_N", "firing_rate_mean_pct",
                    "sops_total", "sops_linear", "sops_attn_dot",
                    "sops_total_rel_to_kr1"])
        for kr, N, fr, tot, lin, ad, rr in zip(keep_rates, Ns, fr_means, totals, linears, attns, rel):
            w.writerow([kr, int(N), fr*100.0,
                        float(tot), float(lin), float(ad),
                        float(rr)])

    # plot (vector)
    plt.figure()
    plt.plot(keep_rates, totals, marker="o", label="Total SOPs")
    plt.plot(keep_rates, linears, marker="o", linestyle="--", label="Linear/MLP SOPs")
    if include_attn_dot:
        plt.plot(keep_rates, attns, marker="o", linestyle="--", label="Attn dot SOPs (q@k^T)")
    plt.xlabel("keep_rate")
    plt.ylabel("Estimated SOPs (ACs) per sample")
    plt.title(f"SOPs vs keep_rate ({args.label}, {args.mode})")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out_fig_prefix + ".pdf")
    plt.savefig(args.out_fig_prefix + ".svg")

    # also plot relative drop
    plt.figure()
    plt.plot(keep_rates, rel, marker="o")
    plt.xlabel("keep_rate")
    plt.ylabel("SOPs / SOPs(keep_rate=1.0)")
    plt.title(f"Relative SOPs drop ({args.label}, {args.mode})")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(args.out_fig_prefix + "_relative.pdf")
    plt.savefig(args.out_fig_prefix + "_relative.svg")

    # print
    print("N_base =", N_base, "| include_attn_dot =", include_attn_dot)
    print("Saved CSV:", args.out_csv)
    print("Saved FIG:", args.out_fig_prefix + ".pdf/.svg (+_relative)")
    print("\nSummary:")
    for kr, N, fr, tot, rr in zip(keep_rates, Ns, fr_means, totals, rel):
        print(f"  kr={kr:<4} N={N:<2d} fr={fr*100:5.2f}% | SOPs={tot:,.0f} | rel={rr:.4f}")


if __name__ == "__main__":
    main()
