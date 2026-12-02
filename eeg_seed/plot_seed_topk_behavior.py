import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from spikingjelly.clock_driven import functional

from eeg_dataset import SEEDDataset
from model import eeg_spikformer_str


def parse_args():
    parser = argparse.ArgumentParser("Plot TopK pooling window-selection behavior on SEED")

    parser.add_argument("--data_dir", type=str, default="./data/seed")
    parser.add_argument("--data_files", type=str, default="1_20131027.mat,1_20131030.mat,1_20131107.mat")
    parser.add_argument("--label_file", type=str, default="label.mat")
    parser.add_argument("--feature_type", type=str, default="de_LDS")

    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--fold_id", type=int, default=1)
    parser.add_argument("--k_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--window_size", type=int, default=16)
    parser.add_argument("--overlap", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--keep_rate", type=float, default=0.75)
    parser.add_argument("--topk_ratio", type=float, default=0.25)

    parser.add_argument("--out_dir", type=str, default="./figures")
    parser.add_argument("--num_bins", type=int, default=10)

    return parser.parse_args()


def build_seed_folds(num_trials, labels, k_folds=5, seed=42):
    """
    与训练逻辑保持一致：在 trial 层面做分层 K 折。
    labels: [num_trials]
    """
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=seed)
    folds = []
    trial_ids = np.arange(num_trials)
    for train_idx, test_idx in skf.split(trial_ids, labels):
        folds.append((train_idx, test_idx))
    return folds


@torch.no_grad()
def collect_topk_behavior(model, loader, device, topk_ratio=0.25):
    model.eval()

    trial_logits = {}
    trial_label = {}

    for inputs, targets, trial_ids in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        logits = model(inputs)  # [B, num_classes]
        functional.reset_net(model)

        logits = logits.detach().cpu()
        targets = targets.detach().cpu()
        trial_ids = trial_ids.detach().cpu()

        for i in range(logits.size(0)):
            tid = int(trial_ids[i].item())
            if tid not in trial_logits:
                trial_logits[tid] = []
                trial_label[tid] = int(targets[i].item())
            trial_logits[tid].append(logits[i])

    records = []

    for tid, logit_list in trial_logits.items():
        x = torch.stack(logit_list, dim=0)  # [M, C]
        probs = torch.softmax(x, dim=1)
        conf = probs.max(dim=1).values.numpy()

        M = x.size(0)
        k = max(1, int(topk_ratio * M))
        topk_idx = torch.topk(torch.tensor(conf), k=k, largest=True).indices.numpy()
        topk_idx = np.sort(topk_idx)

        mean_logits = x.mean(dim=0)
        topk_logits = x[topk_idx].mean(dim=0)

        mean_pred = int(mean_logits.argmax().item())
        topk_pred = int(topk_logits.argmax().item())
        gt = int(trial_label[tid])

        mean_conf = float(torch.softmax(mean_logits, dim=0).max().item())
        topk_conf = float(torch.softmax(topk_logits, dim=0).max().item())

        records.append({
            "tid": tid,
            "gt": gt,
            "conf": conf,
            "topk_idx": topk_idx,
            "mean_pred": mean_pred,
            "topk_pred": topk_pred,
            "mean_conf": mean_conf,
            "topk_conf": topk_conf,
            "num_windows": M,
        })

    return records


def choose_representative_trial(records):
    """
    优先选择：MeanPool 错、TopK 对。
    如果没有，则选择 TopK 对且 TopK 置信度提升最大的 trial。
    如果还没有，则选择 TopK 置信度最高的 trial。
    """
    candidates = [
        r for r in records
        if r["mean_pred"] != r["gt"] and r["topk_pred"] == r["gt"]
    ]
    if len(candidates) > 0:
        return max(candidates, key=lambda r: r["topk_conf"] - r["mean_conf"]), "MeanPool wrong, TopK correct"

    candidates = [
        r for r in records
        if r["topk_pred"] == r["gt"]
    ]
    if len(candidates) > 0:
        return max(candidates, key=lambda r: r["topk_conf"] - r["mean_conf"]), "TopK correct with higher confidence"

    return max(records, key=lambda r: r["topk_conf"]), "Highest TopK confidence"


def compute_selection_ratio(records, num_bins=10):
    """
    统计所有测试 trial 中，不同归一化窗口位置被 TopK 选中的比例。
    这样即使不同 trial 的窗口数不同，也能统一到 [0,1] 位置轴。
    """
    selected_count = np.zeros(num_bins, dtype=np.float64)
    total_count = np.zeros(num_bins, dtype=np.float64)

    for r in records:
        M = r["num_windows"]
        selected = set(r["topk_idx"].tolist())

        if M == 1:
            positions = np.array([0.0])
        else:
            positions = np.arange(M) / float(M - 1)

        bins = np.minimum((positions * num_bins).astype(int), num_bins - 1)

        for idx, b in enumerate(bins):
            total_count[b] += 1
            if idx in selected:
                selected_count[b] += 1

    ratio = selected_count / np.maximum(total_count, 1)
    centers = (np.arange(num_bins) + 0.5) / num_bins
    return centers, ratio


def plot_behavior(rep, reason, centers, ratio, out_path_pdf, out_path_png):
    conf = rep["conf"]
    M = len(conf)
    topk_idx = set(rep["topk_idx"].tolist())

    colors = ["C1" if i in topk_idx else "0.75" for i in range(M)]
    edgecolors = ["black" if i in topk_idx else "0.75" for i in range(M)]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))

    # (a) representative trial confidence distribution
    ax = axes[0]
    ax.bar(np.arange(M), conf, color=colors, edgecolor=edgecolors, linewidth=0.8)
    threshold = np.min(conf[list(topk_idx)])
    ax.axhline(threshold, linestyle="--", linewidth=1.0, color="black", alpha=0.7)

    ax.set_xlabel("Window index")
    ax.set_ylabel("Confidence")
    ax.set_title("(a) Representative trial")
    ax.set_ylim(0, max(1.0, float(conf.max()) + 0.05))

    text = (
        f"Trial ID: {rep['tid']}\n"
        f"GT: {rep['gt']}, Mean: {rep['mean_pred']}, TopK: {rep['topk_pred']}\n"
        f"{reason}"
    )
    ax.text(
        0.02, 0.98, text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, linewidth=0.5)
    )

    # (b) selection ratio over normalized positions
    ax = axes[1]
    ax.bar(centers, ratio, width=0.08, color="0.45", edgecolor="black", linewidth=0.6)
    ax.set_xlabel("Normalized window position")
    ax.set_ylabel("Selection ratio")
    ax.set_title("(b) Selection frequency over trials")
    ax.set_ylim(0, min(1.0, max(0.1, float(ratio.max()) + 0.1)))
    ax.set_xlim(0, 1)

    fig.tight_layout()
    fig.savefig(out_path_pdf, bbox_inches="tight")
    fig.savefig(out_path_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_files = [
        os.path.join(args.data_dir, x.strip())
        for x in args.data_files.split(",")
        if x.strip()
    ]
    label_file = os.path.join(args.data_dir, args.label_file)

    # 先建一个完整 dataset，用来拿 num_trials 和 labels
    full_dataset = SEEDDataset(
        data_files=data_files,
        label_file=label_file,
        window_size=args.window_size,
        overlap=args.overlap,
        selected_trials=None,
        normalize=True,
        feature_type=args.feature_type,
        flatten_bands=True,
    )

    labels = full_dataset.all_trial_labels
    folds = build_seed_folds(
        num_trials=full_dataset.num_trials,
        labels=labels,
        k_folds=args.k_folds,
        seed=args.seed
    )

    fold_index = args.fold_id - 1
    if fold_index < 0 or fold_index >= len(folds):
        raise ValueError(f"fold_id must be in [1, {args.k_folds}]")

    _, test_trials = folds[fold_index]

    dataset_eval = SEEDDataset(
        data_files=data_files,
        label_file=label_file,
        window_size=args.window_size,
        overlap=args.overlap,
        selected_trials=test_trials,
        normalize=True,
        feature_type=args.feature_type,
        flatten_bands=True,
    )

    loader_eval = DataLoader(
        dataset_eval,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    model = eeg_spikformer_str(
        in_channels=310,
        num_classes=3,
        window_size=args.window_size,
        keep_rate=args.keep_rate,
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    state = ckpt["model_state"] if "model_state" in ckpt else ckpt
    model.load_state_dict(state, strict=True)

    records = collect_topk_behavior(
        model=model,
        loader=loader_eval,
        device=device,
        topk_ratio=args.topk_ratio,
    )

    rep, reason = choose_representative_trial(records)
    centers, ratio = compute_selection_ratio(records, num_bins=args.num_bins)

    out_pdf = os.path.join(args.out_dir, "fig_topk_window_behavior.pdf")
    out_png = os.path.join(args.out_dir, "fig_topk_window_behavior.png")

    plot_behavior(
        rep=rep,
        reason=reason,
        centers=centers,
        ratio=ratio,
        out_path_pdf=out_pdf,
        out_path_png=out_png,
    )

    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")
    print("Representative trial:")
    print(rep)
    print("Reason:", reason)


if __name__ == "__main__":
    main()