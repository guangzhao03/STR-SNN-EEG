import argparse
import json
import os
import random
import time

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from spikingjelly.clock_driven import functional
from torch.utils.data import DataLoader

from calibration import (
    TAU_GRID,
    aggregate_trial_logits_topk,
    aggregate_val_trial_logits_for_tau_learning,
    evaluate_trial_predictions,
    learn_temperature,
    softmax_np,
)
from eeg_dataset import SEEDDataset
from eval_utils import (
    collect_window_logits,
    evaluate_trial_level,
    export_window_logits_npz,
    group_records_by_trial,
)
from model import eeg_spikformer_str
from splits import get_loso_split, get_subject_dependent_folds

LOGITS_METHOD_TAGS = {
    "eeg_cb_temp": "M4",
}


def collate_by_trial(batch, max_windows_per_trial=4, seed=None):
    if seed is not None:
        rs = np.random.RandomState(seed)
    else:
        rs = None

    trial_dict = {}
    for item in batch:
        x, y, tid = item[0], item[1], item[2]
        temp = item[5] if len(item) > 5 else None
        tid = int(tid)
        if tid not in trial_dict:
            trial_dict[tid] = {"xs": [], "ys": [], "temps": []}
        trial_dict[tid]["xs"].append(x)
        trial_dict[tid]["ys"].append(int(y))
        trial_dict[tid]["temps"].append(temp)

    groups = []
    for tid, item in trial_dict.items():
        xs = item["xs"]
        if max_windows_per_trial is not None and len(xs) > max_windows_per_trial:
            if rs is None:
                idx = torch.randperm(len(xs))[:max_windows_per_trial].tolist()
            else:
                idx = rs.choice(len(xs), size=max_windows_per_trial, replace=False).tolist()
            xs = [xs[i] for i in idx]
            temps = [item["temps"][i] for i in idx]
        else:
            temps = item["temps"]

        X = torch.stack(xs, dim=0)
        if temps[0] is not None:
            Tstab = torch.stack(temps, dim=0)
        else:
            Tstab = None
        y = torch.tensor(item["ys"][0], dtype=torch.long)
        groups.append((X, y, torch.tensor(tid, dtype=torch.long), Tstab))

    return groups


def parse_args():
    parser = argparse.ArgumentParser(description="Train Spikformer on SEED with trial-level protocol")
    parser.add_argument("--data_dir", type=str, default="./data/seed")
    parser.add_argument("--data_files", type=str, default="1_20131027.mat,1_20131030.mat,1_20131107.mat")
    parser.add_argument("--label_file", type=str, default="label.mat")

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--window_size", type=int, default=16)
    parser.add_argument("--overlap", type=int, default=8)
    parser.add_argument("--T", type=int, default=2)
    parser.add_argument("--keep_rate", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_windows_per_trial", type=int, default=4)

    parser.add_argument("--train_topk_ratio", type=float, default=1.0)
    parser.add_argument("--eval_topk_ratio", type=float, default=1.0)

    parser.add_argument("--score_mode", type=str, default="str_style",
                        choices=["none", "str_style", "eeg_cb", "eeg_cb_temp", "eeg_aware_full"])
    parser.add_argument("--topk_mode", type=str, default="raw_confidence",
                        choices=["mean_pool", "raw_confidence", "calibrated_confidence", "calibrated_entropy"])
    parser.add_argument("--protocol", type=str, default="subject_dependent_5fold",
                        choices=["subject_dependent_5fold", "leave_one_session_out"])
    parser.add_argument("--heldout_session", type=int, default=0, help="0-indexed session for LOSO")
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--temperature_scaling", action="store_true")

    parser.add_argument("--feature_type", type=str, default="de_LDS")
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--no_normalize", action="store_true")

    parser.add_argument("--k_folds", type=int, default=5)
    parser.add_argument("--save_dir", type=str, default="./checkpoints_seed")
    parser.add_argument("--patience", type=int, default=20,
                        help="early stopping patience on val trial Acc; formal Exp1/Exp3 use 10")
    parser.add_argument("--subject_id", type=int, default=1)
    parser.add_argument("--save_logits", action="store_true")
    parser.add_argument("--logits_dir", type=str, default="./results/logits")
    parser.add_argument("--results_dir", type=str, default="./results")
    parser.add_argument("--predictions_dir", type=str, default="./results/loso")
    parser.add_argument("--learn_tau_on_val", action="store_true")
    parser.add_argument("--export_predictions", action="store_true")
    parser.add_argument("--loso_method_tag", type=str, default="")
    parser.add_argument("--run_tag", type=str, default="")
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_run_config(args, fold_id):
    cfg_dir = os.path.join(args.results_dir, "configs")
    os.makedirs(cfg_dir, exist_ok=True)
    tag = args.run_tag or f"s{args.subject_id:02d}_fold{fold_id}_{args.score_mode}"
    path = os.path.join(cfg_dir, f"{tag}.json")
    cfg = {k: getattr(args, k) for k in vars(args)}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, default=str)
    return path


def _effective_topk_ratio(args):
    if args.topk_mode == "mean_pool":
        return 1.0
    return args.eval_topk_ratio


def train_one_epoch_trial_agg(model, dataloader, criterion, optimizer, device, topk_ratio=1.0, topk_mode="raw_confidence"):
    model.train()
    total_loss = 0.0
    total_trials = 0
    correct_trials = 0

    for groups in dataloader:
        optimizer.zero_grad(set_to_none=True)

        X_all, T_all = [], []
        sizes, y_trials = [], []
        for X_tid, y_tid, _tid, T_tid in groups:
            sizes.append(X_tid.size(0))
            X_all.append(X_tid)
            y_trials.append(int(y_tid))
            if T_tid is not None:
                T_all.append(T_tid)

        X_all = torch.cat(X_all, dim=0).to(device)
        if T_all:
            Tstab = torch.cat(T_all, dim=0).to(device)
        else:
            Tstab = None
        y_trials = torch.tensor(y_trials, dtype=torch.long).to(device)

        logits_w = model(X_all, temp_stability=Tstab)
        gate_pen = model.gate_l1_penalty() if hasattr(model, "gate_l1_penalty") else 0.0
        functional.reset_net(model)

        trial_logits_list = []
        start = 0
        for n in sizes:
            logits_seg = logits_w[start:start + n]
            if topk_mode == "mean_pool" or topk_ratio >= 1.0:
                trial_logits = logits_seg.mean(dim=0, keepdim=True)
            else:
                probs = logits_seg.softmax(dim=1)
                conf = probs.max(dim=1).values
                k = max(1, int(topk_ratio * logits_seg.size(0)))
                topk_idx = torch.topk(conf, k=k, largest=True).indices
                trial_logits = logits_seg[topk_idx].mean(dim=0, keepdim=True)
            trial_logits_list.append(trial_logits)
            start += n

        trial_logits = torch.cat(trial_logits_list, dim=0)
        loss = criterion(trial_logits, y_trials) + gate_pen
        loss.backward()
        optimizer.step()
        functional.reset_net(model)

        total_loss += loss.item() * y_trials.size(0)
        total_trials += y_trials.size(0)
        pred = trial_logits.argmax(dim=1)
        correct_trials += (pred == y_trials).sum().item()

    avg_loss = total_loss / max(total_trials, 1)
    acc_trial = 100.0 * correct_trials / max(total_trials, 1)
    return avg_loss, acc_trial


def build_dataset(args, data_files, label_file, trial_ids, norm_stats):
    normalize = not args.no_normalize
    return SEEDDataset(
        data_files=data_files,
        label_file=label_file,
        window_size=args.window_size,
        overlap=args.overlap,
        selected_trials=trial_ids,
        normalize=normalize,
        norm_stats=norm_stats,
        feature_type=args.feature_type,
        flatten_bands=True,
        compute_temp_stability=args.score_mode in ("eeg_cb_temp", "eeg_aware_full"),
        return_metadata=True,
    )


def _learn_tau_from_val(model, loader_val, device, eval_topk):
    val_records, _ = collect_window_logits(model, loader_val, device)
    grouped = group_records_by_trial(val_records)
    val_recs = []
    for tid in sorted(grouped.keys()):
        val_recs.append(
            {
                "y_true": grouped[tid][0]["y_true"],
                "window_logits": np.stack([r["window_logits"] for r in grouped[tid]], axis=0),
            }
        )
    val_trial_logits, val_labels = aggregate_val_trial_logits_for_tau_learning(
        val_recs, topk_ratio=eval_topk
    )
    tau, _ = learn_temperature(val_trial_logits, val_labels, TAU_GRID)
    return float(tau)


def _export_loso_predictions(
    test_records, args, fold_id, tau, eval_topk, topk_mode, test_acc, test_f1,
):
    grouped = group_records_by_trial(test_records)
    os.makedirs(args.predictions_dir, exist_ok=True)
    heldout = args.heldout_session + 1
    tag = args.loso_method_tag or args.score_mode
    out_path = os.path.join(
        args.predictions_dir,
        f"predictions_s{args.subject_id:02d}_testsession{heldout}_{tag}.csv",
    )
    rows = []
    y_true_all, z_all = [], []
    for tid in sorted(grouped.keys()):
        recs = grouped[tid]
        w_logits = np.stack([r["window_logits"] for r in recs], axis=0)
        z_trial, _ = aggregate_trial_logits_topk(
            w_logits, topk_ratio=eval_topk, tau=tau, topk_mode=topk_mode,
        )
        prob = softmax_np(z_trial[None, :], tau=tau)[0]
        pred = int(np.argmax(z_trial))
        gt = recs[0]["y_true"]
        y_true_all.append(gt)
        z_all.append(z_trial)
        rows.append({
            "subject_id": args.subject_id,
            "heldout_session": heldout,
            "trial_id": tid,
            "y_true": gt,
            "y_pred": pred,
            "trial_logits": ";".join(f"{x:.6f}" for x in z_trial),
            "trial_prob": ";".join(f"{x:.6f}" for x in prob),
            "tau": tau,
        })
    metrics = evaluate_trial_predictions(y_true_all, np.stack(z_all, axis=0), tau=tau)
    import csv
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + [
            "acc", "macrof1", "ece", "nll", "brier",
        ])
        writer.writeheader()
        for r in rows:
            r.update({
                "acc": test_acc, "macrof1": test_f1,
                "ece": metrics["ece"], "nll": metrics["nll"], "brier": metrics["brier"],
            })
            writer.writerow(r)
    print(f"Saved predictions: {out_path}")
    return metrics


def run_one_fold(args, device, data_files, label_file, fold_split):
    fold_id = fold_split.fold_id
    train_trials = fold_split.train_trial_ids
    val_trials = fold_split.val_trial_ids
    test_trials = fold_split.test_trial_ids

    normalize = not args.no_normalize
    norm_stats = None
    if normalize:
        norm_stats = SEEDDataset.compute_norm_stats(
            data_files, label_file, train_trials, args.feature_type, flatten_bands=True
        )

    dataset_train = build_dataset(args, data_files, label_file, train_trials, norm_stats)
    dataset_val = build_dataset(args, data_files, label_file, val_trials, norm_stats)
    dataset_test = build_dataset(args, data_files, label_file, test_trials, norm_stats)

    loader_train = DataLoader(
        dataset_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=lambda b: collate_by_trial(b, max_windows_per_trial=args.max_windows_per_trial, seed=args.seed),
    )
    loader_val = DataLoader(
        dataset_val,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    loader_test = DataLoader(
        dataset_test,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    keep_rate = 1.0 if args.score_mode == "none" else args.keep_rate
    model = eeg_spikformer_str(
        in_channels=310,
        num_classes=3,
        window_size=args.window_size,
        keep_rate=keep_rate,
        T=args.T,
        score_mode=args.score_mode,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = -1.0
    best_epoch = 0
    best_f1 = 0.0
    bad_epochs = 0

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, f"seed_fold{fold_id}_best.pth")
    save_run_config(args, fold_id)

    eval_topk = _effective_topk_ratio(args)
    val_topk_mode = "raw_confidence" if args.learn_tau_on_val else args.topk_mode
    print(f"\n===== Fold {fold_id} =====")
    print(f"Train/Val/Test trials: {len(train_trials)}/{len(val_trials)}/{len(test_trials)}")
    print(f"score_mode={args.score_mode} topk_mode={args.topk_mode} keep_rate={keep_rate}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc_t = train_one_epoch_trial_agg(
            model, loader_train, criterion, optimizer, device,
            topk_ratio=args.train_topk_ratio,
            topk_mode=args.topk_mode,
        )
        val_loss_t, val_acc_t, _, val_f1_t, val_cm, _ = evaluate_trial_level(
            model, loader_val, device,
            topk_ratio=eval_topk,
            topk_mode=val_topk_mode,
            tau=1.0,
            criterion=criterion,
        )
        scheduler.step()

        if val_acc_t > best_val_acc:
            best_val_acc = val_acc_t
            best_epoch = epoch
            best_f1 = val_f1_t
            bad_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "val_acc_trial": val_acc_t,
                    "val_macro_f1": val_f1_t,
                    "keep_rate": keep_rate,
                    "score_mode": args.score_mode,
                    "feature_type": args.feature_type,
                },
                ckpt_path,
            )
        else:
            bad_epochs += 1

        kept = float(getattr(model, "last_kept_ratio", 1.0))
        print(
            f"Epoch [{epoch}/{args.epochs}] {time.time()-t0:.1f}s | Kept: {kept:.3f} | "
            f"Train Acc: {train_acc_t:.2f}% | Val Acc: {val_acc_t:.2f}% | Val F1: {val_f1_t:.2f}% | "
            f"Best Val: {best_val_acc:.2f}% @ epoch {best_epoch} | Patience: {bad_epochs}/{args.patience}"
        )
        if bad_epochs >= args.patience:
            print("Early stopping triggered.")
            break

    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state"])

    tau = 1.0
    test_topk_mode = args.topk_mode
    if args.learn_tau_on_val:
        tau = _learn_tau_from_val(model, loader_val, device, eval_topk)
        print(f"Learned tau={tau:.3f} from validation (trial-level NLL grid search)")

    test_loss_t, test_acc_t, _, test_f1_t, test_cm, test_records = evaluate_trial_level(
        model, loader_test, device,
        topk_ratio=eval_topk,
        topk_mode=test_topk_mode,
        tau=tau,
        criterion=criterion,
    )
    print(f"Test Acc: {test_acc_t:.2f}% | Test Macro-F1: {test_f1_t:.2f}%")
    print("Test confusion matrix:")
    print(test_cm)

    if args.export_predictions:
        _export_loso_predictions(
            test_records, args, fold_id, tau, eval_topk, test_topk_mode, test_acc_t, test_f1_t,
        )

    if args.save_logits and args.score_mode in LOGITS_METHOD_TAGS:
        os.makedirs(args.logits_dir, exist_ok=True)
        _, _, _, _, _, val_records = evaluate_trial_level(
            model, loader_val, device, topk_ratio=eval_topk, topk_mode="raw_confidence", tau=1.0,
        )
        method_tag = LOGITS_METHOD_TAGS[args.score_mode]
        val_path = os.path.join(
            args.logits_dir,
            f"seed_s{args.subject_id:02d}_fold{fold_id}_{method_tag}_val.npz",
        )
        test_path = os.path.join(
            args.logits_dir,
            f"seed_s{args.subject_id:02d}_fold{fold_id}_{method_tag}_test.npz",
        )
        export_window_logits_npz(val_records, val_path, args.subject_id, fold_id, "val")
        export_window_logits_npz(test_records, test_path, args.subject_id, fold_id, "test")
        print(f"Saved logits: {val_path} | {test_path}")

    return best_val_acc, best_f1, test_acc_t, test_f1_t


def load_all_labels(data_files, label_file):
    labels_one_session = sio.loadmat(label_file)["label"][0]
    labels_one_session = (labels_one_session + 1).astype(np.int64)
    return np.concatenate([labels_one_session for _ in range(len(data_files))], axis=0)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_files = [os.path.join(args.data_dir, x.strip()) for x in args.data_files.split(",") if x.strip()]
    label_file = os.path.join(args.data_dir, args.label_file)

    for f in data_files:
        if not os.path.exists(f):
            raise FileNotFoundError(f"找不到数据文件: {f}")
    if not os.path.exists(label_file):
        raise FileNotFoundError(f"找不到标签文件: {label_file}")

    all_labels = load_all_labels(data_files, label_file)

    print(f"--- SEED | Device: {device} | protocol={args.protocol} | score_mode={args.score_mode} ---")
    for f in data_files:
        print(" ", f)

    if args.protocol == "leave_one_session_out":
        fold_splits = [get_loso_split(all_labels, args.heldout_session, val_ratio=args.val_ratio, seed=args.seed)]
    else:
        fold_splits = get_subject_dependent_folds(
            all_labels, k_folds=args.k_folds, seed=args.seed, val_ratio=args.val_ratio
        )

    val_accs, val_f1s, test_accs, test_f1s = [], [], [], []
    fold_results = []
    for fold_split in fold_splits:
        v_acc, v_f1, t_acc, t_f1 = run_one_fold(args, device, data_files, label_file, fold_split)
        val_accs.append(v_acc)
        val_f1s.append(v_f1)
        test_accs.append(t_acc)
        test_f1s.append(t_f1)
        fold_results.append(
            {
                "fold_id": int(fold_split.fold_id),
                "val_acc": float(v_acc),
                "val_macro_f1": float(v_f1),
                "test_acc": float(t_acc),
                "test_macro_f1": float(t_f1),
            }
        )

    val_accs = np.array(val_accs, dtype=np.float32)
    val_f1s = np.array(val_f1s, dtype=np.float32)
    test_accs = np.array(test_accs, dtype=np.float32)
    test_f1s = np.array(test_f1s, dtype=np.float32)

    summary = {
        "subject_id": args.subject_id,
        "score_mode": args.score_mode,
        "topk_mode": args.topk_mode,
        "protocol": args.protocol,
        "heldout_session": int(args.heldout_session) if args.protocol == "leave_one_session_out" else None,
        "loso_method_tag": args.loso_method_tag,
        "keep_rate": 1.0 if args.score_mode == "none" else args.keep_rate,
        "eval_topk_ratio": args.eval_topk_ratio,
        "T": args.T,
        "folds": fold_results,
        "mean_val_acc": float(val_accs.mean()),
        "std_val_acc": float(val_accs.std(ddof=1)) if len(val_accs) > 1 else 0.0,
        "mean_val_macro_f1": float(val_f1s.mean()),
        "mean_test_acc": float(test_accs.mean()),
        "std_test_acc": float(test_accs.std(ddof=1)) if len(test_accs) > 1 else 0.0,
        "mean_test_macro_f1": float(test_f1s.mean()),
        "std_test_macro_f1": float(test_f1s.std(ddof=1)) if len(test_f1s) > 1 else 0.0,
    }
    os.makedirs(args.save_dir, exist_ok=True)
    with open(os.path.join(args.save_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n===== Final Summary =====")
    print(f"Mean Val Acc: {val_accs.mean():.2f}% | Std: {val_accs.std(ddof=1):.2f}%")
    print(f"Mean Val Macro-F1: {val_f1s.mean():.2f}% | Std: {val_f1s.std(ddof=1):.2f}%")
    print(f"Mean Test Acc: {test_accs.mean():.2f}% | Std: {test_accs.std(ddof=1):.2f}%")
    print(f"Mean Test Macro-F1: {test_f1s.mean():.2f}% | Std: {test_f1s.std(ddof=1):.2f}%")


if __name__ == "__main__":
    main()
