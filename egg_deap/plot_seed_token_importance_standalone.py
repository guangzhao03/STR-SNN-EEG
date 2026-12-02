import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

from seed_model import eeg_spikformer_str
from seed_eeg_dataset import SEEDDataset
from spikingjelly.clock_driven import functional


def parse_args():
    parser = argparse.ArgumentParser(
        description="Standalone visualization of token importance for SEED without modifying original code."
    )
    parser.add_argument("--data_dir", type=str, default="./data/seed")
    parser.add_argument("--data_files", type=str, default="1_20131027.mat,1_20131030.mat,1_20131107.mat")
    parser.add_argument("--label_file", type=str, default="label.mat")

    parser.add_argument("--ckpt", type=str, required=True, help="Path to trained SEED checkpoint")
    parser.add_argument("--keep_rate", type=float, default=0.75)
    parser.add_argument("--window_size", type=int, default=16)
    parser.add_argument("--overlap", type=int, default=8)
    parser.add_argument("--feature_type", type=str, default="de_LDS")

    parser.add_argument("--mode", type=str, default="mean", choices=["single", "mean"],
                        help="single: visualize one window; mean: average over multiple windows")
    parser.add_argument("--sample_idx", type=int, default=0,
                        help="Used only in single mode")
    parser.add_argument("--num_samples", type=int, default=20,
                        help="Used only in mean mode")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out_prefix", type=str, default="./figures/seed_token_importance")
    return parser.parse_args()


def load_checkpoint(model, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)

    if isinstance(ckpt, dict):
        if "model_state" in ckpt:
            state_dict = ckpt["model_state"]
        elif "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt
    else:
        state_dict = ckpt

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print("Checkpoint loaded.")
    if len(missing) > 0:
        print("Missing keys:", missing)
    if len(unexpected) > 0:
        print("Unexpected keys:", unexpected)


@torch.no_grad()
def extract_token_scores_from_first_block(model, x):
    """
    x: [1, C, L]
    Returns:
        score      [N]
        keep_mask  [N]
        activity   [N]
        saliency   [N]
    """
    model.eval()

    # 与原模型 forward_features 保持一致
    if x.dim() == 3:
        x = x.unsqueeze(0).repeat(model.T, 1, 1, 1)   # [T, B, C, L]

    x = model.patch_embed(x)                          # [T, B, N, C]
    x = x + model.pos_embed
    x = model.pos_drop(x)

    blk = model.block[0]

    # 复现 SparseBlock 里 guided_score 的计算
    x_for_guide = x.permute(0, 1, 3, 2)              # [T, B, C, N]
    x_refined, _ = blk.attention_guide(x_for_guide)
    x_refined = x_refined.permute(0, 1, 3, 2)        # [T, B, N, C]

    x_guide_flat = x + x_refined                     # [T, B, N, C]

    raw_activity = x_guide_flat.abs().mean(dim=[0, 3])  # [B, N]
    spatial_mean = x_guide_flat.mean(dim=2, keepdim=True)
    raw_saliency = (x_guide_flat - spatial_mean).abs().mean(dim=[0, 3])  # [B, N]

    def normalize(score):
        min_val = score.min(dim=-1, keepdim=True)[0]
        max_val = score.max(dim=-1, keepdim=True)[0]
        return (score - min_val) / (max_val - min_val + 1e-6)

    norm_activity = normalize(raw_activity)
    norm_saliency = normalize(raw_saliency)
    guided_score = norm_activity + norm_saliency      # [B, N]

    B, N = guided_score.shape
    k = max(1, min(N, int(round(N * float(blk.keep_rate)))))

    topk_indices = torch.topk(guided_score, k, dim=-1).indices
    keep_mask = torch.zeros_like(guided_score)
    keep_mask.scatter_(1, topk_indices, 1.0)

    # 当前脚本默认 B=1
    score = guided_score[0].detach().cpu().numpy()
    activity = norm_activity[0].detach().cpu().numpy()
    saliency = norm_saliency[0].detach().cpu().numpy()
    keep_mask = keep_mask[0].detach().cpu().numpy()

    functional.reset_net(model)
    return score, keep_mask, activity, saliency


def plot_single(score, keep_mask, activity, saliency, out_prefix, sample_meta):
    token_idx = np.arange(len(score))
    kept_idx = np.where(keep_mask > 0.5)[0]
    pruned_idx = np.where(keep_mask <= 0.5)[0]

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)

    # 子图1：token importance
    ax = axes[0]
    if len(pruned_idx) > 0:
        ax.bar(pruned_idx, score[pruned_idx], alpha=0.5, label="Pruned tokens")
    if len(kept_idx) > 0:
        ax.bar(kept_idx, score[kept_idx], alpha=0.9, label="Kept tokens")
    ax.set_title("Token importance scores")
    ax.set_xlabel("Token index")
    ax.set_ylabel("STR score")
    ax.legend()

    # 子图2：keep mask
    ax = axes[1]
    markerline, stemlines, baseline = ax.stem(token_idx, keep_mask, basefmt=" ")
    plt.setp(markerline, markersize=5)
    plt.setp(stemlines, linewidth=1.2)
    ax.set_title("Token keep mask")
    ax.set_xlabel("Token index")
    ax.set_ylabel("Kept or pruned")
    ax.set_yticks([0, 1])
    ax.set_ylim(-0.1, 1.1)

    fig.suptitle(
        f"SEED token importance visualization | "
        f"sample_idx={sample_meta['sample_idx']}, trial_id={sample_meta['trial_id']}, label={sample_meta['label']}",
        fontsize=12
    )

    out_png = out_prefix + "_single.png"
    out_pdf = out_prefix + "_single.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    out_npz = out_prefix + "_single.npz"
    np.savez(
        out_npz,
        score=score,
        keep_mask=keep_mask,
        activity=activity,
        saliency=saliency,
        sample_idx=sample_meta["sample_idx"],
        trial_id=sample_meta["trial_id"],
        label=sample_meta["label"],
    )

    print(f"Saved figure: {out_png}")
    print(f"Saved figure: {out_pdf}")
    print(f"Saved values: {out_npz}")


def plot_mean(scores, keep_masks, activities, saliencies, out_prefix, used_indices):
    mean_score = np.mean(np.stack(scores, axis=0), axis=0)
    mean_keep = np.mean(np.stack(keep_masks, axis=0), axis=0)
    mean_activity = np.mean(np.stack(activities, axis=0), axis=0)
    mean_saliency = np.mean(np.stack(saliencies, axis=0), axis=0)

    token_idx = np.arange(len(mean_score))

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), constrained_layout=True)

    # 子图1：平均 importance
    ax = axes[0]
    ax.bar(token_idx, mean_score, alpha=0.8, label="Mean STR score")
    ax.plot(token_idx, mean_activity, marker="o", linewidth=1.2, label="Mean normalized activity")
    ax.plot(token_idx, mean_saliency, marker="s", linewidth=1.2, label="Mean normalized saliency")
    ax.set_title("Average token importance scores")
    ax.set_xlabel("Token index")
    ax.set_ylabel("Score")
    ax.legend()

    # 子图2：token 被保留频率
    ax = axes[1]
    ax.bar(token_idx, mean_keep, alpha=0.85)
    ax.set_title("Token keep frequency across sampled windows")
    ax.set_xlabel("Token index")
    ax.set_ylabel("Keep frequency")
    ax.set_ylim(0.0, 1.05)

    fig.suptitle(
        f"SEED token importance visualization averaged over {len(used_indices)} windows",
        fontsize=12
    )

    out_png = out_prefix + "_mean.png"
    out_pdf = out_prefix + "_mean.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    out_npz = out_prefix + "_mean.npz"
    np.savez(
        out_npz,
        mean_score=mean_score,
        mean_keep=mean_keep,
        mean_activity=mean_activity,
        mean_saliency=mean_saliency,
        used_indices=np.array(used_indices, dtype=np.int64),
    )

    print(f"Saved figure: {out_png}")
    print(f"Saved figure: {out_pdf}")
    print(f"Saved values: {out_npz}")


def main():
    args = parse_args()

    os.makedirs(os.path.dirname(args.out_prefix), exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_files = [os.path.join(args.data_dir, x.strip()) for x in args.data_files.split(",") if x.strip()]
    label_file = os.path.join(args.data_dir, args.label_file)

    for f in data_files:
        if not os.path.exists(f):
            raise FileNotFoundError(f"Data file not found: {f}")
    if not os.path.exists(label_file):
        raise FileNotFoundError(f"Label file not found: {label_file}")
    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    dataset = SEEDDataset(
        data_files=data_files,
        label_file=label_file,
        window_size=args.window_size,
        overlap=args.overlap,
        selected_trials=None,
        normalize=True,
        feature_type=args.feature_type,
        flatten_bands=True,
    )

    model = eeg_spikformer_str(
        in_channels=310,
        num_classes=3,
        window_size=args.window_size,
        keep_rate=args.keep_rate
    ).to(device)

    load_checkpoint(model, args.ckpt, device)

    if args.mode == "single":
        if args.sample_idx < 0 or args.sample_idx >= len(dataset):
            raise ValueError(f"sample_idx out of range: {args.sample_idx}, dataset size={len(dataset)}")

        x, y, tid = dataset[args.sample_idx]
        x = x.unsqueeze(0).to(device)   # [1, C, L]

        score, keep_mask, activity, saliency = extract_token_scores_from_first_block(model, x)

        sample_meta = {
            "sample_idx": int(args.sample_idx),
            "trial_id": int(tid),
            "label": int(y),
        }
        plot_single(score, keep_mask, activity, saliency, args.out_prefix, sample_meta)

    else:
        n = min(args.num_samples, len(dataset))
        all_indices = np.arange(len(dataset))
        chosen = np.random.choice(all_indices, size=n, replace=False)

        scores, keep_masks, activities, saliencies = [], [], [], []

        for idx in chosen:
            x, y, tid = dataset[idx]
            x = x.unsqueeze(0).to(device)

            score, keep_mask, activity, saliency = extract_token_scores_from_first_block(model, x)

            scores.append(score)
            keep_masks.append(keep_mask)
            activities.append(activity)
            saliencies.append(saliency)

        plot_mean(scores, keep_masks, activities, saliencies, args.out_prefix, chosen.tolist())


if __name__ == "__main__":
    main()