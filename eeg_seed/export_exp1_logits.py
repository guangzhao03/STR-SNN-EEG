"""Re-export val/test window logits from saved Exp1 checkpoints (no retraining)."""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import DataLoader

from eeg_dataset import SEEDDataset
from eval_utils import evaluate_trial_level, export_window_logits_npz
from model import eeg_spikformer_str
from splits import get_subject_dependent_folds

METHOD_TAGS = {
    "eeg_cb_temp": "M4",
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp1_dir", type=str, default="./results/exp1_runs/M4")
    ap.add_argument("--data_dir", type=str, default="./data/seed")
    ap.add_argument("--label_file", type=str, default="label.mat")
    ap.add_argument("--logits_dir", type=str, default="./results/logits")
    ap.add_argument("--score_mode", type=str, default="eeg_cb_temp")
    ap.add_argument("--method_tag", type=str, default=None)
    ap.add_argument("--subject_id", type=int, default=None)
    ap.add_argument("--k_folds", type=int, default=5)
    ap.add_argument("--eval_topk_ratio", type=float, default=0.25)
    ap.add_argument("--keep_rate", type=float, default=0.75)
    ap.add_argument("--T", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=4)
    return ap.parse_args()


def load_labels(data_files, label_file):
    labels_one = (sio.loadmat(label_file)["label"][0] + 1).astype(np.int64)
    return np.concatenate([labels_one for _ in range(len(data_files))], axis=0)


def find_data_files(data_dir: str, sid: int):
    files = sorted(glob.glob(os.path.join(data_dir, f"{sid}_*.mat")))
    if not files:
        raise FileNotFoundError(f"No data for subject {sid}")
    return files


def export_subject(args, sid: int, device: torch.device):
    data_files = find_data_files(args.data_dir, sid)
    label_file = os.path.join(args.data_dir, args.label_file)
    all_labels = load_labels(data_files, label_file)
    sub_dir = os.path.join(args.exp1_dir, f"sub{sid:02d}")
    method_tag = args.method_tag or METHOD_TAGS[args.score_mode]

    for fold_split in get_subject_dependent_folds(
        all_labels, k_folds=args.k_folds, seed=args.seed, val_ratio=args.val_ratio
    ):
        fold_id = fold_split.fold_id
        ckpt_path = os.path.join(sub_dir, f"seed_fold{fold_id}_best.pth")
        if not os.path.exists(ckpt_path):
            print(f"[SKIP] s{sid:02d} fold{fold_id}: missing {ckpt_path}")
            continue

        norm_stats = SEEDDataset.compute_norm_stats(
            data_files, label_file, fold_split.train_trial_ids, "de_LDS", flatten_bands=True
        )

        def make_ds(trial_ids):
            return SEEDDataset(
                data_files=data_files,
                label_file=label_file,
                selected_trials=trial_ids,
                normalize=True,
                norm_stats=norm_stats,
                feature_type="de_LDS",
                flatten_bands=True,
                compute_temp_stability=args.score_mode in ("eeg_cb_temp", "eeg_aware_full"),
                return_metadata=True,
            )

        loader_val = DataLoader(
            make_ds(fold_split.val_trial_ids),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        loader_test = DataLoader(
            make_ds(fold_split.test_trial_ids),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )

        model = eeg_spikformer_str(
            in_channels=310,
            num_classes=3,
            window_size=16,
            keep_rate=args.keep_rate,
            T=args.T,
            score_mode=args.score_mode,
        ).to(device)
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state"])

        _, _, _, _, _, val_records = evaluate_trial_level(
            model, loader_val, device,
            topk_ratio=args.eval_topk_ratio,
            topk_mode="raw_confidence",
            tau=1.0,
        )
        _, _, _, _, _, test_records = evaluate_trial_level(
            model, loader_test, device,
            topk_ratio=args.eval_topk_ratio,
            topk_mode="raw_confidence",
            tau=1.0,
        )

        val_path = os.path.join(
            args.logits_dir,
            f"seed_s{sid:02d}_fold{fold_id}_{method_tag}_val.npz",
        )
        test_path = os.path.join(
            args.logits_dir,
            f"seed_s{sid:02d}_fold{fold_id}_{method_tag}_test.npz",
        )
        export_window_logits_npz(val_records, val_path, sid, fold_id, "val")
        export_window_logits_npz(test_records, test_path, sid, fold_id, "test")
        print(f"Exported s{sid:02d} fold{fold_id} -> {os.path.basename(val_path)}")


def main():
    args = parse_args()
    os.makedirs(args.logits_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    subjects = [args.subject_id] if args.subject_id else list(range(1, 16))
    for sid in subjects:
        export_subject(args, sid, device)
    print("Logits export finished.")


if __name__ == "__main__":
    main()
