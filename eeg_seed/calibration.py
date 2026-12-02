"""Temperature scaling, TopK scoring, and trial-level calibration metrics."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

TAU_GRID = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0]


def softmax_np(logits: np.ndarray, tau: float = 1.0) -> np.ndarray:
    z = logits / max(tau, 1e-6)
    z = z - z.max(axis=-1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / exp_z.sum(axis=-1, keepdims=True)


def compute_nll(probs: np.ndarray, labels: np.ndarray) -> float:
    probs = np.clip(probs, 1e-12, 1.0)
    idx = np.arange(len(labels))
    return float(-np.log(probs[idx, labels]).mean())


def compute_brier(probs: np.ndarray, labels: np.ndarray, num_classes: int = 3) -> float:
    one_hot = np.zeros((len(labels), num_classes), dtype=np.float64)
    one_hot[np.arange(len(labels)), labels] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        if not np.any(mask):
            continue
        bin_acc = accuracies[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += mask.mean() * abs(bin_acc - bin_conf)
    return float(ece)


def normalized_entropy(probs: np.ndarray, num_classes: int = 3) -> np.ndarray:
    probs = np.clip(probs, 1e-12, 1.0)
    ent = -(probs * np.log(probs)).sum(axis=1)
    return ent / max(np.log(num_classes), 1e-6)


def compute_window_topk_scores(
    window_logits: np.ndarray,
    tau: float,
    topk_mode: str,
    num_classes: int = 3,
) -> np.ndarray:
    probs = softmax_np(window_logits, tau=tau)
    confidence = probs.max(axis=1)
    if topk_mode in ("raw_confidence", "calibrated_confidence"):
        return confidence
    if topk_mode == "calibrated_entropy":
        uncertainty = normalized_entropy(probs, num_classes=num_classes)
        return confidence * (1.0 - uncertainty)
    if topk_mode == "mean_pool":
        return np.ones(len(window_logits), dtype=np.float64)
    raise ValueError(f"Unknown topk_mode: {topk_mode}")


def aggregate_trial_logits_topk(
    window_logits: np.ndarray,
    topk_ratio: float,
    tau: float,
    topk_mode: str = "raw_confidence",
    num_classes: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(window_logits)
    if topk_ratio >= 1.0 or topk_mode == "mean_pool":
        return window_logits.mean(axis=0), np.arange(n, dtype=np.int64)

    scores = compute_window_topk_scores(window_logits, tau=tau, topk_mode=topk_mode, num_classes=num_classes)
    k = max(1, int(topk_ratio * n))
    selected = np.argsort(-scores)[:k]
    return window_logits[selected].mean(axis=0), selected


def aggregate_val_trial_logits_for_tau_learning(
    val_records: Sequence[Dict],
    topk_ratio: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fixed protocol: raw confidence TopK ratio=0.25 -> trial-level logits."""
    trial_logits_list: List[np.ndarray] = []
    trial_labels_list: List[int] = []
    for rec in val_records:
        z_trial, _ = aggregate_trial_logits_topk(
            rec["window_logits"],
            topk_ratio=topk_ratio,
            tau=1.0,
            topk_mode="raw_confidence",
        )
        trial_logits_list.append(z_trial)
        trial_labels_list.append(int(rec["y_true"]))
    return np.stack(trial_logits_list, axis=0), np.asarray(trial_labels_list, dtype=np.int64)


def learn_temperature(
    trial_logits: np.ndarray,
    trial_labels: np.ndarray,
    tau_grid: Optional[Sequence[float]] = None,
) -> Tuple[float, float]:
    if tau_grid is None:
        tau_grid = TAU_GRID
    best_tau = 1.0
    best_nll = float("inf")
    for tau in tau_grid:
        probs = softmax_np(trial_logits, tau=float(tau))
        nll = compute_nll(probs, trial_labels)
        if nll < best_nll:
            best_nll = nll
            best_tau = float(tau)
    return best_tau, best_nll


def evaluate_trial_predictions(
    y_true: Sequence[int],
    z_trials: np.ndarray,
    tau: float,
) -> Dict[str, float]:
    labels = np.asarray(y_true, dtype=np.int64)
    probs = softmax_np(z_trials, tau=tau)
    preds = probs.argmax(axis=1)

    from sklearn.metrics import f1_score

    acc = float((preds == labels).mean() * 100.0)
    macro_f1 = float(f1_score(labels, preds, average="macro") * 100.0)
    return {
        "acc": acc,
        "macro_f1": macro_f1,
        "ece": compute_ece(probs, labels),
        "nll": compute_nll(probs, labels),
        "brier": compute_brier(probs, labels),
    }
