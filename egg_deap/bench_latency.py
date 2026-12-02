import os
import time
import argparse
import numpy as np
import torch
from spikingjelly.clock_driven import functional

from model import eeg_spikformer_str
from eeg_dataset import DEAPDataset
from torch.utils.data import DataLoader


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="./data/deap")
    ap.add_argument("--subject_id", type=int, default=1)
    ap.add_argument("--label_type", type=str, default="valence", choices=["valence", "arousal"])
    ap.add_argument("--window_size", type=int, default=128)
    ap.add_argument("--overlap", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--keep_rates", type=str, default="1.0,0.75,0.5,0.25")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--out_csv", type=str, default="./kprate/latency_keep_rate.csv")
    return ap.parse_args()


@torch.no_grad()
def measure_latency_ms(model, batch_x, device, warmup=50, iters=200):
    model.eval()
    x = batch_x.to(device, non_blocking=True)

    # warmup
    for _ in range(warmup):
        _ = model(x)
        functional.reset_net(model)
    if device.type == "cuda":
        torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = model(x)
        functional.reset_net(model)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)

    times = np.array(times, dtype=np.float64)
    return float(times.mean()), float(times.std(ddof=1))


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    file_name = f"s{args.subject_id:02d}.dat"
    data_file = os.path.join(args.data_dir, file_name)
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"Missing: {data_file}")

    # 用真实数据拿一个 batch（比随机输入更靠谱）
    ds = DEAPDataset(
        data_file=data_file,
        window_size=args.window_size,
        overlap=args.overlap,
        label_type=args.label_type,
        normalize=args.normalize,
        selected_trials=None,
        use_bands=False
    )
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    batch = next(iter(dl))
    batch_x = batch[0]  # [B,C,L]

    keep_rates = [float(x.strip()) for x in args.keep_rates.split(",") if x.strip()]

    rows = []
    for kr in keep_rates:
        model = eeg_spikformer_str(
            pretrained=False,
            in_channels=32,
            window_size=args.window_size,
            keep_rate=kr
        ).to(device)

        mean_ms, std_ms = measure_latency_ms(
            model, batch_x, device, warmup=args.warmup, iters=args.iters
        )

        # last_kept_ratio 需要 forward 后才会有（我们刚测完一定有）
        kept = getattr(model, "last_kept_ratio", kr)
        rows.append((kr, kept, mean_ms, std_ms))

        print(f"[keep_rate={kr}] last_kept_ratio={kept:.3f} | latency={mean_ms:.3f}±{std_ms:.3f} ms")

    # save csv
    with open(args.out_csv, "w", encoding="utf-8") as f:
        f.write("keep_rate,last_kept_ratio,latency_mean_ms,latency_std_ms\n")
        for kr, kept, m, s in rows:
            f.write(f"{kr},{kept},{m},{s}\n")

    print("Saved CSV:", args.out_csv)


if __name__ == "__main__":
    main()