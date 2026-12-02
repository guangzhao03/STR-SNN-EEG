import os
import glob
import csv
import time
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
    ap.add_argument("--exp_dir", type=str, required=True)

    ap.add_argument("--keep_rate", type=float, required=True)
    ap.add_argument("--T", type=int, required=True)

    ap.add_argument("--feature_type", type=str, default="de_LDS")
    ap.add_argument("--window_size", type=int, default=16)
    ap.add_argument("--overlap", type=int, default=8)

    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--normalize", action="store_true")

    ap.add_argument("--max_batches_eff", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--num_batches_lat", type=int, default=200)
    ap.add_argument("--device", type=str, default="cuda")

    # analytic SOPs 参数
    ap.add_argument("--embed_dim", type=int, default=310)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--mlp_ratio", type=float, default=4.0)
    ap.add_argument("--patch_kernel", type=int, default=3)
    ap.add_argument("--patch_stride", type=int, default=2)
    ap.add_argument("--patch_pad", type=int, default=1)

    ap.add_argument("--out_fold_csv", type=str, default=None)
    ap.add_argument("--out_summary_csv", type=str, default=None)
    return ap.parse_args()


def simple_collate(batch):
    xs = [b[0] for b in batch]
    return torch.stack(xs, dim=0)


def find_fold_ckpts(exp_dir: str):
    cand = sorted(glob.glob(os.path.join(exp_dir, "seed_fold*_best.pth")))
    if not cand:
        raise FileNotFoundError(f"No fold checkpoints found under {exp_dir}")
    return cand


def find_all_sessions(data_dir: str):
    files = sorted(glob.glob(os.path.join(data_dir, "*.mat")))
    files = [f for f in files if os.path.basename(f) != "label.mat"]
    if len(files) == 0:
        raise FileNotFoundError(f"No session mat files found in {data_dir}")
    return files


def build_full_loader(args):
    data_files = find_all_sessions(args.data_dir)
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


def estimate_sops_analytic(fr_percent, keep_rate, T, window_size, embed_dim, depth, mlp_ratio,
                           patch_kernel=3, patch_stride=2, patch_pad=1, include_attn_dot=False):
    fr = fr_percent / 100.0
    N_base = (window_size + 2 * patch_pad - patch_kernel) // patch_stride + 1
    N = max(1, min(N_base, int(round(N_base * keep_rate))))
    hidden = int(embed_dim * mlp_ratio)

    per_token_linear = fr * (4 * embed_dim * embed_dim + 2 * embed_dim * hidden)
    sops_linear = depth * T * (N * per_token_linear)

    sops_attn_dot = 0.0
    if include_attn_dot:
        sops_attn_dot = depth * T * ((fr * fr) * (N * N) * embed_dim)

    total = sops_linear + sops_attn_dot
    return total / 1e3  # K


@torch.no_grad()
def measure_fr_and_sops(model, loader, args, device="cuda", max_batches=50):
    model.eval().to(device)
    fr_meter = FRMeter(model)

    fr_vals = []
    sops_vals_k = []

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

        fr = fr_meter.value_percent()
        sops_k = estimate_sops_analytic(
            fr_percent=fr,
            keep_rate=args.keep_rate,
            T=args.T,
            window_size=args.window_size,
            embed_dim=args.embed_dim,
            depth=args.depth,
            mlp_ratio=args.mlp_ratio,
            patch_kernel=args.patch_kernel,
            patch_stride=args.patch_stride,
            patch_pad=args.patch_pad,
            include_attn_dot=False
        )

        fr_vals.append(fr)
        sops_vals_k.append(sops_k)

    fr_meter.close()

    fr_vals = np.array(fr_vals, dtype=np.float64)
    sops_vals_k = np.array(sops_vals_k, dtype=np.float64)

    return {
        "fr_mean": float(fr_vals.mean()),
        "fr_std": float(fr_vals.std(ddof=1)) if len(fr_vals) > 1 else 0.0,
        "sops_mean_k": float(sops_vals_k.mean()),
        "sops_std_k": float(sops_vals_k.std(ddof=1)) if len(sops_vals_k) > 1 else 0.0,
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
        window_size=args.window_size,
        keep_rate=args.keep_rate,
        T=args.T
    )
    return model


def main():
    args = parse_args()

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA 不可用，自动切到 CPU")
        device = "cpu"

    if args.out_fold_csv is None:
        args.out_fold_csv = os.path.join(args.exp_dir, "seed_efficiency_fold.csv")
    if args.out_summary_csv is None:
        args.out_summary_csv = os.path.join(args.exp_dir, "seed_efficiency_summary.csv")

    os.makedirs(os.path.dirname(args.out_fold_csv), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_summary_csv), exist_ok=True)

    fold_ckpts = find_fold_ckpts(args.exp_dir)
    loader, data_files = build_full_loader(args)

    fold_rows = []

    for ckpt_path in fold_ckpts:
        fold_name = os.path.basename(ckpt_path)
        print("=" * 70)
        print(f"[{fold_name}]")

        model = build_model(args)
        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state.get("model_state", state), strict=False)

        eff = measure_fr_and_sops(
            model=model,
            loader=loader,
            args=args,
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

        row = {
            "fold_ckpt": fold_name,
            "n_sessions": len(data_files),
            "fr_mean_percent": eff["fr_mean"],
            "fr_std_percent": eff["fr_std"],
            "sops_mean_k": eff["sops_mean_k"],
            "sops_std_k": eff["sops_std_k"],
            "latency_mean_ms": lat["lat_mean_ms"],
            "latency_std_ms": lat["lat_std_ms"],
            "device": device,
            "keep_rate": args.keep_rate,
            "T": args.T,
        }
        fold_rows.append(row)

        print(
            f"FR={row['fr_mean_percent']:.3f}±{row['fr_std_percent']:.3f}% | "
            f"SOPs={row['sops_mean_k']:.3f}±{row['sops_std_k']:.3f} K | "
            f"Latency={row['latency_mean_ms']:.3f}±{row['latency_std_ms']:.3f} ms"
        )

    fieldnames = list(fold_rows[0].keys())
    with open(args.out_fold_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(fold_rows)

    def mean_std(key):
        vals = np.array([r[key] for r in fold_rows], dtype=np.float64)
        return float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0

    fr_mean, fr_std = mean_std("fr_mean_percent")
    sops_mean, sops_std = mean_std("sops_mean_k")
    lat_mean, lat_std = mean_std("latency_mean_ms")

    summary_rows = [{
        "keep_rate": args.keep_rate,
        "T": args.T,
        "n_folds": len(fold_rows),
        "fr_mean_percent": fr_mean,
        "fr_std_percent": fr_std,
        "sops_mean_k": sops_mean,
        "sops_std_k": sops_std,
        "latency_mean_ms": lat_mean,
        "latency_std_ms": lat_std,
        "device": device,
    }]

    with open(args.out_summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nSaved:")
    print(" -", args.out_fold_csv)
    print(" -", args.out_summary_csv)
    print("\n5-fold mean summary:")
    print(f"FR = {fr_mean:.3f} ± {fr_std:.3f} %")
    print(f"SOPs(analytic) = {sops_mean:.3f} ± {sops_std:.3f} K")
    print(f"Latency = {lat_mean:.3f} ± {lat_std:.3f} ms")


if __name__ == "__main__":
    main()