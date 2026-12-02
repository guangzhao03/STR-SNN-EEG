import os
import glob
import argparse
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from spikingjelly.clock_driven import functional

from model import eeg_spikformer_str
from eeg_dataset import DEAPDataset


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="./data/deap")
    ap.add_argument("--base_dir", type=str, default="./kprate")

    ap.add_argument("--label", type=str, required=True, choices=["valence", "arousal"])
    ap.add_argument("--train_topk", type=str, required=True)
    ap.add_argument("--mode", type=str, default="meanpool", choices=["meanpool", "eval0.25", "eval0p25"])

    ap.add_argument("--keep_rates", type=str, default="0.25,0.5,0.75,1.0")
    ap.add_argument("--window_size", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_batches", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)

    ap.add_argument("--subject_id", type=int, default=1)
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--use_random_input", action="store_true")

    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out_csv", type=str, default="./kprate/latency_keep_rate.csv")
    return ap.parse_args()


def kr_tag(kr: float) -> str:
    if abs(kr - 0.25) < 1e-9: return "0p25"
    if abs(kr - 0.5) < 1e-9:  return "0p5"
    if abs(kr - 0.75) < 1e-9: return "0p75"
    if abs(kr - 1.0) < 1e-9:  return "1p0"
    return f"{kr:.2f}".replace(".", "p")


def find_one_ckpt(exp_dir: str, label="valence", prefer_sub=1):
    prefer = os.path.join(exp_dir, f"ckpt_sub{prefer_sub:02d}", f"sub{prefer_sub:02d}_{label}_fold*_best.pth")
    cands = sorted(glob.glob(prefer))
    if cands:
        return cands[0]

    cands = sorted(glob.glob(os.path.join(exp_dir, "ckpt_sub??", f"sub??_{label}_fold*_best.pth")))
    if cands:
        return cands[0]

    cands = sorted(glob.glob(os.path.join(exp_dir, "**", "*.pth"), recursive=True))
    if cands:
        return cands[0]

    raise FileNotFoundError(f"No checkpoint found under: {exp_dir}")


# ✅ 关键：把各种奇怪 batch 统一提取成 inputs Tensor
def extract_inputs(batch):
    # case1: batch already tensor [B,C,L]
    if torch.is_tensor(batch):
        return batch

    # case2: batch is tuple like (x,y,tid) or (x,y)
    if isinstance(batch, (tuple, list)) and len(batch) > 0:
        # train/eval dataloader 常见：batch = (inputs, targets, trial_ids)
        if torch.is_tensor(batch[0]):
            return batch[0]

        # case3: batch 是 list of samples，sample=(x,y,tid)
        # 例如：[(x1,y1,tid1), (x2,y2,tid2), ...]
        if isinstance(batch[0], (tuple, list)) and torch.is_tensor(batch[0][0]):
            xs = [b[0] for b in batch]
            return torch.stack(xs, dim=0)

    raise TypeError(f"Cannot extract inputs from batch type: {type(batch)}")


# ✅ 强制 DataLoader 输出成 Tensor
def simple_collate(batch):
    # batch: list of samples
    # sample: (x,y,tid) or (x,y) or x
    if torch.is_tensor(batch[0]):
        return torch.stack(batch, dim=0)
    if isinstance(batch[0], (tuple, list)) and torch.is_tensor(batch[0][0]):
        xs = [b[0] for b in batch]
        return torch.stack(xs, dim=0)
    raise TypeError("Unsupported sample format for simple_collate")


@torch.no_grad()
def measure_latency(model, loader, device, warmup=30, num_batches=200):
    model.eval().to(device)

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)

    times_ms = []
    it = iter(loader)

    # warmup
    for _ in range(warmup):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        x = extract_inputs(batch).to(device, non_blocking=True)
        _ = model(x)
        functional.reset_net(model)
        if use_cuda:
            torch.cuda.synchronize()

    # measure
    it = iter(loader)
    for _ in range(num_batches):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        x = extract_inputs(batch).to(device, non_blocking=True)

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
        times_ms.append(float(t))

    arr = np.array(times_ms, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)), int(arr.shape[0])


def build_loader_real(args):
    file_name = f"s{args.subject_id:02d}.dat"
    data_file = os.path.join(args.data_dir, file_name)
    ds = DEAPDataset(
        data_file=data_file,
        window_size=args.window_size,
        overlap=0,
        label_type=args.label,
        normalize=args.normalize,
        selected_trials=None,
        use_bands=False
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
        collate_fn=simple_collate,  # ✅ 强制输出 Tensor
    )
    return loader


def build_loader_random(args, in_channels=32):
    x = torch.randn(args.batch_size, in_channels, args.window_size)

    class _Wrap:
        def __iter__(self):
            while True:
                yield x

    return _Wrap()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    mode_dir = "meanpool" if args.mode == "meanpool" else "eval0.25"
    keep_rates = [float(x.strip()) for x in args.keep_rates.split(",") if x.strip()]

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA not available, fallback to cpu")
        device = "cpu"

    loader = build_loader_random(args) if args.use_random_input else build_loader_real(args)

    rows = []
    for kr in keep_rates:
        tag = kr_tag(kr)
        exp_dir = os.path.join(args.base_dir, f"{args.label}_train{args.train_topk}_{mode_dir}_kr{tag}")
        ckpt = find_one_ckpt(exp_dir, label=args.label, prefer_sub=1)

        model = eeg_spikformer_str(
            pretrained=False,
            in_channels=32,
            window_size=args.window_size,
            keep_rate=kr
        )
        state = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(state.get("model_state", state), strict=False)

        mean_ms, std_ms, n = measure_latency(
            model, loader, device=device, warmup=args.warmup, num_batches=args.num_batches
        )

        kept = float(getattr(model, "last_kept_ratio", 1.0))
        print(f"[{args.label}] kr={kr} | latency={mean_ms:.3f}±{std_ms:.3f} ms | kept={kept:.3f} | ckpt={os.path.basename(ckpt)}")
        rows.append((kr, kept, mean_ms, std_ms, n, device))

    with open(args.out_csv, "w", encoding="utf-8") as f:
        f.write("keep_rate,last_kept_ratio,latency_mean_ms,latency_std_ms,n_batches,device\n")
        for kr, kept, m, s, n, dev in rows:
            f.write(f"{kr},{kept:.6f},{m:.6f},{s:.6f},{n},{dev}\n")

    print("Saved:", args.out_csv)


if __name__ == "__main__":
    main()