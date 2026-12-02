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

    ap.add_argument("--subjects", type=str, default="1-32",
                    help="e.g. '1-32' or '1,2,3,8'")

    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--use_random_input", action="store_true")

    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out_csv", type=str, default=None,
                    help="Aggregated CSV (auto if None)")
    ap.add_argument("--out_detail_csv", type=str, default=None,
                    help="Per-subject detail CSV (auto if None)")
    return ap.parse_args()


def parse_subjects(s: str):
    s = s.strip()
    if "," in s:
        return [int(x) for x in s.split(",") if x.strip()]
    if "-" in s:
        a, b = s.split("-")
        a, b = int(a), int(b)
        return list(range(a, b + 1))
    return [int(s)]


def kr_tag(kr: float) -> str:
    if abs(kr - 0.25) < 1e-9: return "0p25"
    if abs(kr - 0.5) < 1e-9:  return "0p5"
    if abs(kr - 0.75) < 1e-9: return "0p75"
    if abs(kr - 1.0) < 1e-9:  return "1p0"
    return f"{kr:.2f}".replace(".", "p")


def find_ckpt_for_subject(exp_dir: str, label: str, subject_id: int):
    """
    优先找：exp_dir/ckpt_subXX/subXX_label_fold*_best.pth
    再找：exp_dir/ckpt_sub??/sub??_label_fold*_best.pth
    最后兜底：exp_dir/**/*.pth
    """
    prefer = os.path.join(exp_dir, f"ckpt_sub{subject_id:02d}", f"sub{subject_id:02d}_{label}_fold*_best.pth")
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


def simple_collate(batch):
    # batch: list of samples
    # sample: (x,y,tid) or (x,y) or x
    if torch.is_tensor(batch[0]):
        return torch.stack(batch, dim=0)
    if isinstance(batch[0], (tuple, list)) and torch.is_tensor(batch[0][0]):
        xs = [b[0] for b in batch]
        return torch.stack(xs, dim=0)
    raise TypeError("Unsupported sample format for simple_collate")


def build_loader_real(data_dir, subject_id, label, window_size, batch_size, normalize):
    file_name = f"s{subject_id:02d}.dat"
    data_file = os.path.join(data_dir, file_name)
    ds = DEAPDataset(
        data_file=data_file,
        window_size=window_size,
        overlap=0,
        label_type=label,
        normalize=normalize,
        selected_trials=None,
        use_bands=False
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
        collate_fn=simple_collate,
    )
    return loader


def build_loader_random(batch_size, in_channels, window_size):
    x = torch.randn(batch_size, in_channels, window_size)

    class _Wrap:
        def __iter__(self):
            while True:
                yield x

    return _Wrap()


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

        x = batch.to(device, non_blocking=True) if torch.is_tensor(batch) else batch[0].to(device, non_blocking=True)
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

        x = batch.to(device, non_blocking=True) if torch.is_tensor(batch) else batch[0].to(device, non_blocking=True)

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


def main():
    args = parse_args()
    subjects = parse_subjects(args.subjects)
    keep_rates = [float(x.strip()) for x in args.keep_rates.split(",") if x.strip()]

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA not available, fallback to cpu")
        device = "cpu"

    mode_dir = "meanpool" if args.mode == "meanpool" else "eval0.25"

    # auto output names
    if args.out_csv is None:
        args.out_csv = os.path.join(args.base_dir, f"latency_keep_rate_{args.label}_{mode_dir}.csv")
    if args.out_detail_csv is None:
        args.out_detail_csv = os.path.join(args.base_dir, f"latency_subject_detail_{args.label}_{mode_dir}.csv")

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    detail_rows = []  # subject_id, keep_rate, latency_mean_ms, latency_std_ms, n_batches, ckpt
    agg_rows = []     # keep_rate, mean_over_subj, std_over_subj, sem_over_subj, n_subj

    # 逐 keep_rate 跑所有 subject
    for kr in keep_rates:
        tag = kr_tag(kr)
        exp_dir = os.path.join(args.base_dir, f"{args.label}_train{args.train_topk}_{mode_dir}_kr{tag}")

        subj_means = []

        for sid in subjects:
            ckpt = find_ckpt_for_subject(exp_dir, label=args.label, subject_id=sid)

            model = eeg_spikformer_str(
                pretrained=False,
                in_channels=32,
                window_size=args.window_size,
                keep_rate=kr
            )
            state = torch.load(ckpt, map_location="cpu")
            model.load_state_dict(state.get("model_state", state), strict=False)

            loader = build_loader_random(args.batch_size, 32, args.window_size) if args.use_random_input else \
                     build_loader_real(args.data_dir, sid, args.label, args.window_size, args.batch_size, args.normalize)

            mean_ms, std_ms, n = measure_latency(
                model, loader, device=device, warmup=args.warmup, num_batches=args.num_batches
            )

            detail_rows.append((sid, kr, mean_ms, std_ms, n, os.path.basename(ckpt)))
            subj_means.append(mean_ms)

            print(f"[{args.label}] kr={kr} | sub{sid:02d} latency={mean_ms:.3f}±{std_ms:.3f} ms | ckpt={os.path.basename(ckpt)}")

        subj_means = np.array(subj_means, dtype=np.float64)
        mean_over = float(subj_means.mean())
        std_over = float(subj_means.std(ddof=1)) if len(subj_means) > 1 else 0.0
        sem_over = float(std_over / np.sqrt(len(subj_means))) if len(subj_means) > 0 else 0.0
        agg_rows.append((kr, mean_over, std_over, sem_over, len(subj_means), device))

        print(f"[{args.label}] kr={kr} | Across-subject latency = {mean_over:.3f} ± {std_over:.3f} ms (std), SEM={sem_over:.3f}, n={len(subj_means)}")

    # save detail csv
    with open(args.out_detail_csv, "w", encoding="utf-8") as f:
        f.write("subject_id,keep_rate,latency_mean_ms,latency_std_ms,n_batches,ckpt\n")
        for sid, kr, m, s, n, ck in detail_rows:
            f.write(f"{sid},{kr},{m:.6f},{s:.6f},{n},{ck}\n")

    # save aggregated csv
    with open(args.out_csv, "w", encoding="utf-8") as f:
        f.write("keep_rate,latency_mean_ms_over_subjects,latency_std_ms_over_subjects,latency_sem_ms_over_subjects,n_subjects,device\n")
        for kr, m, s, sem, nsub, dev in agg_rows:
            f.write(f"{kr},{m:.6f},{s:.6f},{sem:.6f},{nsub},{dev}\n")

    print("Saved:")
    print(" -", args.out_detail_csv)
    print(" -", args.out_csv)


if __name__ == "__main__":
    main()