"""Verify train/val/test split isolation and logits separation."""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import scipy.io as sio

from splits import assert_disjoint_splits, assert_loso_session_isolation, get_loso_split, get_subject_dependent_folds


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="./data/seed")
    ap.add_argument("--label_file", type=str, default="label.mat")
    ap.add_argument("--num_sessions", type=int, default=3)
    ap.add_argument("--logits_dir", type=str, default="./results/logits_smoke")
    return ap.parse_args()


def load_labels(data_dir, label_file, num_sessions):
    label_path = os.path.join(data_dir, label_file)
    labels_one = (sio.loadmat(label_path)["label"][0] + 1).astype(np.int64)
    return np.concatenate([labels_one for _ in range(num_sessions)])


def check_5fold(labels, seed=42):
    folds = get_subject_dependent_folds(labels, k_folds=5, seed=seed, val_ratio=0.2)
    for f in folds:
        assert_disjoint_splits(f.train_trial_ids, f.val_trial_ids, f.test_trial_ids)
        print(f"[OK] 5-fold fold{f.fold_id}: train={len(f.train_trial_ids)} val={len(f.val_trial_ids)} test={len(f.test_trial_ids)}")


def check_loso(labels, seed=42):
    for s in range(3):
        f = get_loso_split(labels, heldout_session=s, val_ratio=0.2, seed=seed)
        assert_loso_session_isolation(f.train_trial_ids, f.val_trial_ids, f.test_trial_ids, test_session=s)
        print(f"[OK] LOSO session{s}: train={len(f.train_trial_ids)} val={len(f.val_trial_ids)} test={len(f.test_trial_ids)}")


def check_logits(logits_dir):
    val_files = glob.glob(os.path.join(logits_dir, "*_val.npz"))
    test_files = glob.glob(os.path.join(logits_dir, "*_test.npz"))
    if not val_files and not test_files:
        print(f"[SKIP] no logits under {logits_dir}")
        return
    for vf in val_files:
        base = os.path.basename(vf).replace("_val.npz", "")
        tf = os.path.join(logits_dir, base + "_test.npz")
        assert os.path.exists(tf), f"missing test logits for {base}"
        v = np.load(vf)
        t = np.load(tf)
        assert v["split"].item() == "val" or str(v["split"]) == "val"
        assert t["split"].item() == "test" or str(t["split"]) == "test"
        if set(v["trial_id"]) & set(t["trial_id"]):
            raise AssertionError(f"val/test trial overlap in {base}")
        print(f"[OK] logits {base}: val_windows={len(v['trial_id'])} test_windows={len(t['trial_id'])}")


def main():
    args = parse_args()
    labels = load_labels(args.data_dir, args.label_file, args.num_sessions)
    print("=== Split leakage checks ===")
    check_5fold(labels)
    check_loso(labels)
    print("=== Logits separation checks ===")
    check_logits(args.logits_dir)
    print("All checks passed.")


if __name__ == "__main__":
    main()
