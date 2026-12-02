"""Trial-level evaluation, TopK aggregation, and logits export."""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score
from spikingjelly.clock_driven import functional

from calibration import (
    aggregate_trial_logits_topk,
    compute_window_topk_scores,
    evaluate_trial_predictions,
    softmax_np,
)


def _topk_ratio_for_mode(topk_mode: str, topk_ratio: float) -> float:
    if topk_mode == "mean_pool":
        return 1.0
    return topk_ratio


@torch.no_grad()
def collect_window_logits(
    model: nn.Module,
    dataloader,
    device: torch.device,
    criterion: Optional[nn.Module] = None,
) -> Tuple[List[Dict], float]:
    model.eval()
    records: List[Dict] = []
    total_loss = 0.0
    total_windows = 0

    for batch in dataloader:
        if len(batch) == 6:
            inputs, targets, trial_ids, session_ids, window_ids, temp_stab = batch
            temp_stab = temp_stab.to(device) if temp_stab is not None else None
        else:
            inputs, targets, trial_ids = batch[:3]
            session_ids = window_ids = temp_stab = None

        inputs = inputs.to(device)
        targets = targets.to(device)

        logits = model(inputs, temp_stability=temp_stab)
        if criterion is not None:
            loss = criterion(logits, targets)
            total_loss += loss.item() * inputs.size(0)
        functional.reset_net(model)
        total_windows += inputs.size(0)

        for i in range(logits.size(0)):
            rec = {
                "trial_id": int(trial_ids[i].item()),
                "window_id": int(window_ids[i].item()) if window_ids is not None else i,
                "session_id": int(session_ids[i].item()) if session_ids is not None else -1,
                "y_true": int(targets[i].item()),
                "window_logits": logits[i].detach().cpu().numpy(),
            }
            records.append(rec)

    avg_loss = total_loss / max(total_windows, 1)
    return records, avg_loss


def group_records_by_trial(records: List[Dict]) -> Dict[int, List[Dict]]:
    grouped: Dict[int, List[Dict]] = {}
    for rec in records:
        tid = rec["trial_id"]
        grouped.setdefault(tid, []).append(rec)
    for tid in grouped:
        grouped[tid].sort(key=lambda r: r["window_id"])
    return grouped


@torch.no_grad()
def evaluate_trial_level(
    model: nn.Module,
    dataloader,
    device: torch.device,
    topk_ratio: float = 1.0,
    topk_mode: str = "raw_confidence",
    tau: float = 1.0,
    criterion: Optional[nn.Module] = None,
) -> Tuple[float, float, int, float, np.ndarray, List[Dict]]:
    records, avg_loss = collect_window_logits(model, dataloader, device, criterion)
    grouped = group_records_by_trial(records)

    effective_ratio = _topk_ratio_for_mode(topk_mode, topk_ratio)
    y_true, y_pred, z_trials = [], [], []

    for tid in sorted(grouped.keys()):
        trial_recs = grouped[tid]
        w_logits = np.stack([r["window_logits"] for r in trial_recs], axis=0)
        z_trial, _ = aggregate_trial_logits_topk(
            w_logits,
            topk_ratio=effective_ratio,
            tau=tau,
            topk_mode=topk_mode,
        )
        gt = trial_recs[0]["y_true"]
        pred = int(np.argmax(z_trial))
        y_true.append(gt)
        y_pred.append(pred)
        z_trials.append(z_trial)

    z_trials_arr = np.stack(z_trials, axis=0)
    trial_acc = 100.0 * np.mean(np.array(y_true) == np.array(y_pred))
    macro_f1 = 100.0 * f1_score(y_true, y_pred, average="macro")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    return avg_loss, trial_acc, len(y_true), macro_f1, cm, records


def export_window_logits_npz(
    records: List[Dict],
    out_path: str,
    subject_id: int,
    fold_id: int,
    split: str,
) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    trial_ids = np.array([r["trial_id"] for r in records], dtype=np.int64)
    window_ids = np.array([r["window_id"] for r in records], dtype=np.int64)
    y_true = np.array([r["y_true"] for r in records], dtype=np.int64)
    window_logits = np.stack([r["window_logits"] for r in records], axis=0)
    session_ids = np.array([r.get("session_id", -1) for r in records], dtype=np.int64)

    np.savez(
        out_path,
        subject_id=np.int32(subject_id),
        fold_id=np.int32(fold_id),
        split=np.array(split),
        trial_id=trial_ids,
        window_id=window_ids,
        session_id=session_ids,
        y_true=y_true,
        window_logits=window_logits,
    )


def offline_eval_from_records(
    records: List[Dict],
    topk_ratio: float,
    topk_mode: str,
    tau: float,
) -> Dict[str, float]:
    grouped = group_records_by_trial(records)
    y_true, z_trials = [], []
    for tid in sorted(grouped.keys()):
        trial_recs = grouped[tid]
        w_logits = np.stack([r["window_logits"] for r in trial_recs], axis=0)
        z_trial, _ = aggregate_trial_logits_topk(
            w_logits,
            topk_ratio=_topk_ratio_for_mode(topk_mode, topk_ratio),
            tau=tau,
            topk_mode=topk_mode,
        )
        y_true.append(trial_recs[0]["y_true"])
        z_trials.append(z_trial)
    return evaluate_trial_predictions(y_true, np.stack(z_trials, axis=0), tau=tau)
