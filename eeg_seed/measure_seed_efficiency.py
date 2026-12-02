import os
import glob
import csv
import time
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from spikingjelly.clock_driven import functional
from spikingjelly.clock_driven.neuron import MultiStepLIFNode

from model import eeg_spikformer_str
from eeg_dataset import SEEDDataset


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="./data/seed")
    ap.add_argument("--label_file", type=str, default="label.mat")

    # 某一个配置目录，里面有 sub01 ... sub15
    ap.add_argument("--exp_dir", type=str, required=True)

    ap.add_argument("--keep_rate", type=float, required=True)
    ap.add_argument("--feature_type", type=str, default="de_LDS")
    ap.add_argument("--window_size", type=int, default=16)
    ap.add_argument("--overlap", type=int, default=8)

    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--normalize", action="store_true")

    # FR 测多少个 batch
    ap.add_argument("--max_batches_eff", type=int, default=50)

    # latency
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--num_batches_lat", type=int, default=200)
    ap.add_argument("--device", type=str, default="cuda")

    # ===== 解析版 SOPs 所需模型超参，和你当前 SEED model.py 对齐 =====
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

    ap.add_argument("--score_mode", type=str, default="str_style",
                    choices=["none", "str_style", "eeg_cb", "eeg_cb_temp", "eeg_aware_full"])

    ap.add_argument("--out_subject_csv", type=str, default=None)
    ap.add_argument("--out_summary_csv", type=str, default=None)
    return ap.parse_args()


def simple_collate(batch):
    xs = [b[0] for b in batch]
    return torch.stack(xs, dim=0)


def find_subject_ckpt(exp_dir: str, sid: int):
    sub = f"sub{sid:02d}"
    sub_path = os.path.join(exp_dir, sub)

    for pattern in (
        os.path.join(sub_path, "seed_fold*_best.pth"),
        os.path.join(sub_path, "checkpoints", "seed_fold*_best.pth"),
    ):
        cand = sorted(glob.glob(pattern))
        if cand:
            return cand[0]

    cand = sorted(glob.glob(os.path.join(sub_path, "**", "*.pth"), recursive=True))
    if cand:
        return cand[0]

    raise FileNotFoundError(f"No checkpoint found for {sub} under {exp_dir}")


def find_subject_sessions(data_dir: str, sid: int):
    files = sorted(glob.glob(os.path.join(data_dir, f"{sid}_*.mat")))
    if len(files) == 0:
        raise FileNotFoundError(f"No session mat files found for subject {sid} in {data_dir}")
    return files


def build_subject_loader(args, sid: int):
    data_files = find_subject_sessions(args.data_dir, sid)
    label_file = os.path.join(args.data_dir, args.label_file)

    ds = SEEDDataset(
        data_files=data_files,
        label_file=label_file,
        window_size=args.window_size,
        overlap=args.overlap,
        selected_trials=None,
        normalize=args.normalize,
        feature_type=args.feature_type,
        flatten_bands=True,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=simple_collate,
    )
    return loader, data_files


class FRMeter:
    def __init__(self, model: nn.Module):
        self.total_spikes = 0.0
        self.total_elems = 0
        self.handles = []

        for m in model.modules():
            if isinstance(m, MultiStepLIFNode):
                h = m.register_forward_hook(self._hook)
                self.handles.append(h)

    def _hook(self, module, inp, out):
        if not torch.is_tensor(out):
            return
        y = out.detach()
        self.total_spikes += float(y.float().sum().item())
        self.total_elems += int(y.numel())

    def reset(self):
        self.total_spikes = 0.0
        self.total_elems = 0

    def value_percent(self):
        if self.total_elems == 0:
            return 0.0
        return 100.0 * self.total_spikes / self.total_elems

    def close(self):
        for h in self.handles:
            h.remove()


def compute_num_tokens(window_size, k, s, p):
    return (window_size + 2 * p - k) // s + 1


def estimate_sops_per_sample(
    kr, fr, *,
    N_base, T, depth, dim, heads, mlp_ratio, include_attn_dot
):
    """
    和你之前 DEAP 脚本完全一致的解析版 SOPs 口径：
      - linear / proj / MLP
      - 可选 q@k^T attn dot
    """
    N = int(round(N_base * float(kr)))
    N = max(1, min(N, N_base))

    hidden = int(dim * mlp_ratio)

    per_token_linear = fr * (
        3 * dim * dim +     # Q K V
        1 * dim * dim +     # proj
        dim * hidden +      # fc1
        hidden * dim        # fc2
    )
    sops_linear = depth * T * (N * per_token_linear)

    sops_attn_dot = 0.0
    if include_attn_dot:
        sops_attn_dot = depth * T * ((fr * fr) * (N * N) * dim)

    total = sops_linear + sops_attn_dot
    return total, sops_linear, sops_attn_dot, N


@torch.no_grad()
def measure_fr(model, loader, device="cuda", max_batches=50):
    model.eval().to(device)

    fr_meter = FRMeter(model)
    fr_vals = []

    it = iter(loader)
    for _ in range(max_batches):
        try:
            x = next(it)
        except StopIteration:
            it = iter(loader)
            x = next(it)

        x = x.to(device, non_blocking=True)

        fr_meter.reset()
        _ = model(x)
        functional.reset_net(model)

        fr_vals.append(fr_meter.value_percent())

    fr_meter.close()

    fr_vals = np.array(fr_vals, dtype=np.float64)
    return {
        "fr_mean": float(fr_vals.mean()),
        "fr_std": float(fr_vals.std(ddof=1)) if len(fr_vals) > 1 else 0.0,
    }


@torch.no_grad()
def measure_latency(model, loader, device="cuda", warmup=30, num_batches=200):
    model.eval().to(device)

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)

    it = iter(loader)

    for _ in range(warmup):
        try:
            x = next(it)
        except StopIteration:
            it = iter(loader)
            x = next(it)

        x = x.to(device, non_blocking=True)
        _ = model(x)
        functional.reset_net(model)
        if use_cuda:
            torch.cuda.synchronize()

    vals = []
    it = iter(loader)
    for _ in range(num_batches):
        try:
            x = next(it)
        except StopIteration:
            it = iter(loader)
            x = next(it)

        x = x.to(device, non_blocking=True)

        if use_cuda:
            starter.record()
            _ = model(x)
            ender.record()
            torch.cuda.synchronize()
            t = starter.elapsed_time(ender)
        else:
            t0 = time.perf_counter()
            _ = model(x)
            t1 = time.perf_counter()
            t = (t1 - t0) * 1000.0

        functional.reset_net(model)
        vals.append(float(t))

    vals = np.array(vals, dtype=np.float64)
    return {
        "lat_mean_ms": float(vals.mean()),
        "lat_std_ms": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
    }


def build_model(args):
    model = eeg_spikformer_str(
        pretrained=False,
        in_channels=310,
        num_classes=3,
        window_size=args.window_size,
        keep_rate=args.keep_rate,
        T=args.T,
        score_mode=args.score_mode,
    )
    return model


def main():
    args = parse_args()
    include_attn_dot = args.include_attn_dot and (not args.no_include_attn_dot)

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA 不可用，自动切到 CPU")
        device = "cpu"

    if args.out_subject_csv is None:
        args.out_subject_csv = os.path.join(args.exp_dir, "seed15_efficiency_subject.csv")
    if args.out_summary_csv is None:
        args.out_summary_csv = os.path.join(args.exp_dir, "seed15_efficiency_summary.csv")

    os.makedirs(os.path.dirname(args.out_subject_csv), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_summary_csv), exist_ok=True)

    N_base = compute_num_tokens(
        args.window_size,
        args.patch_kernel,
        args.patch_stride,
        args.patch_pad
    )

    subject_rows = []

    for sid in range(1, 16):
        sub = f"sub{sid:02d}"
        print("=" * 70)
        print(f"[{sub}]")
        ckpt = find_subject_ckpt(args.exp_dir, sid)
        loader, data_files = build_subject_loader(args, sid)

        model = build_model(args)
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state.get("model_state", state), strict=False)

        fr_out = measure_fr(
            model=model,
            loader=loader,
            device=device,
            max_batches=args.max_batches_eff,
        )

        lat = measure_latency(
            model=model,
            loader=loader,
            device=device,
            warmup=args.warmup,
            num_batches=args.num_batches_lat,
        )

        total_sops, linear_sops, attn_sops, kept_N = estimate_sops_per_sample(
            args.keep_rate,
            fr_out["fr_mean"] / 100.0,
            N_base=N_base,
            T=args.T,
            depth=args.depth,
            dim=args.embed_dim,
            heads=args.num_heads,
            mlp_ratio=args.mlp_ratio,
            include_attn_dot=include_attn_dot
        )

        # dense 对应 keep_rate=1.0，同 FR 口径下的解析 dense ops
        dense_total_sops, _, _, _ = estimate_sops_per_sample(
            1.0,
            fr_out["fr_mean"] / 100.0,
            N_base=N_base,
            T=args.T,
            depth=args.depth,
            dim=args.embed_dim,
            heads=args.num_heads,
            mlp_ratio=args.mlp_ratio,
            include_attn_dot=include_attn_dot
        )

        row = {
            "subject_id": sid,
            "checkpoint": os.path.basename(ckpt),
            "n_sessions": len(data_files),
            "tokens_N": kept_N,
            "fr_mean_percent": fr_out["fr_mean"],
            "fr_std_percent": fr_out["fr_std"],
            "sops_analytic_mean": total_sops,
            "sops_analytic_mean_k": total_sops / 1e3,
            "sops_analytic_mean_m": total_sops / 1e6,
            "sops_linear_mean": linear_sops,
            "sops_attn_dot_mean": attn_sops,
            "dense_sops_analytic_mean": dense_total_sops,
            "dense_sops_analytic_mean_k": dense_total_sops / 1e3,
            "dense_sops_analytic_mean_m": dense_total_sops / 1e6,
            "latency_mean_ms": lat["lat_mean_ms"],
            "latency_std_ms": lat["lat_std_ms"],
            "device": device,
        }
        subject_rows.append(row)

        print(
            f"FR={row['fr_mean_percent']:.3f}±{row['fr_std_percent']:.3f}% | "
            f"SOPs(analytic)={row['sops_analytic_mean_k']:.3f} K | "
            f"DenseSOPs={row['dense_sops_analytic_mean_k']:.3f} K | "
            f"Latency={row['latency_mean_ms']:.3f}±{row['latency_std_ms']:.3f} ms"
        )

    fieldnames = list(subject_rows[0].keys())
    with open(args.out_subject_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(subject_rows)

    def mean_std(key):
        vals = np.array([r[key] for r in subject_rows], dtype=np.float64)
        return float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0

    fr_mean, fr_std = mean_std("fr_mean_percent")
    sops_mean_k, sops_std_k = mean_std("sops_analytic_mean_k")
    sops_mean_m, sops_std_m = mean_std("sops_analytic_mean_m")
    dense_mean_k, dense_std_k = mean_std("dense_sops_analytic_mean_k")
    dense_mean_m, dense_std_m = mean_std("dense_sops_analytic_mean_m")
    lat_mean, lat_std = mean_std("latency_mean_ms")

    summary_rows = [{
        "n_subjects": len(subject_rows),
        "tokens_N_mean": float(np.mean([r["tokens_N"] for r in subject_rows])),
        "fr_mean_percent": fr_mean,
        "fr_std_percent": fr_std,
        "sops_analytic_mean_k": sops_mean_k,
        "sops_analytic_std_k": sops_std_k,
        "sops_analytic_mean_m": sops_mean_m,
        "sops_analytic_std_m": sops_std_m,
        "dense_sops_analytic_mean_k": dense_mean_k,
        "dense_sops_analytic_std_k": dense_std_k,
        "dense_sops_analytic_mean_m": dense_mean_m,
        "dense_sops_analytic_std_m": dense_std_m,
        "latency_mean_ms": lat_mean,
        "latency_std_ms": lat_std,
        "device": device,
        "include_attn_dot": include_attn_dot,
    }]

    with open(args.out_summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nSaved:")
    print(" -", args.out_subject_csv)
    print(" -", args.out_summary_csv)
    print("\nAcross-subject summary:")
    print(f"FR = {fr_mean:.3f} ± {fr_std:.3f} %")
    print(f"SOPs(analytic) = {sops_mean_k:.3f} ± {sops_std_k:.3f} K")
    print(f"Dense SOPs(analytic) = {dense_mean_k:.3f} ± {dense_std_k:.3f} K")
    print(f"Latency = {lat_mean:.3f} ± {lat_std:.3f} ms")
    print(f"N_base = {N_base} | include_attn_dot = {include_attn_dot}")


if __name__ == "__main__":
    main()