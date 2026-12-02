"""Trial-level split utilities for SEED experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

TRIALS_PER_SESSION = 15


def trial_to_session(trial_id: int, trials_per_session: int = TRIALS_PER_SESSION) -> int:
    return int(trial_id) // trials_per_session


def session_trial_ids(session_idx: int, trials_per_session: int = TRIALS_PER_SESSION) -> np.ndarray:
    start = session_idx * trials_per_session
    return np.arange(start, start + trials_per_session, dtype=np.int64)


def assert_disjoint_splits(
    train_trial_ids: Iterable[int],
    val_trial_ids: Iterable[int],
    test_trial_ids: Iterable[int],
) -> None:
    train_set = set(map(int, train_trial_ids))
    val_set = set(map(int, val_trial_ids))
    test_set = set(map(int, test_trial_ids))
    assert train_set.isdisjoint(val_set), f"train/val overlap: {train_set & val_set}"
    assert train_set.isdisjoint(test_set), f"train/test overlap: {train_set & test_set}"
    assert val_set.isdisjoint(test_set), f"val/test overlap: {val_set & test_set}"


def assert_loso_session_isolation(
    train_trial_ids: Iterable[int],
    val_trial_ids: Iterable[int],
    test_trial_ids: Iterable[int],
    test_session: int,
    trials_per_session: int = TRIALS_PER_SESSION,
) -> None:
    assert_disjoint_splits(train_trial_ids, val_trial_ids, test_trial_ids)
    test_session_ids = set(session_trial_ids(test_session, trials_per_session))
    train_sessions = {trial_to_session(t, trials_per_session) for t in train_trial_ids}
    val_sessions = {trial_to_session(t, trials_per_session) for t in val_trial_ids}
    assert test_session not in train_sessions, "test session appears in train trials"
    assert test_session not in val_sessions, "test session appears in val trials"
    assert set(map(int, test_trial_ids)).issubset(test_session_ids), "test trials must belong to held-out session"
    train_set = set(map(int, train_trial_ids))
    val_set = set(map(int, val_trial_ids))
    assert train_set.isdisjoint(test_session_ids), "train trials overlap held-out session"
    assert val_set.isdisjoint(test_session_ids), "val trials overlap held-out session"


def split_val_from_train(
    train_trial_ids: Sequence[int],
    train_labels: Sequence[int],
    val_ratio: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    train_trial_ids = np.asarray(train_trial_ids, dtype=np.int64)
    train_labels = np.asarray(train_labels, dtype=np.int64)
    if len(train_trial_ids) < 2:
        raise ValueError("Need at least 2 train trials to create a validation split.")

    n_val = max(1, int(round(len(train_trial_ids) * val_ratio)))
    if n_val >= len(train_trial_ids):
        n_val = max(1, len(train_trial_ids) - 1)

    stratify = train_labels if len(np.unique(train_labels)) > 1 else None
    fit_trials, val_trials = train_test_split(
        train_trial_ids,
        test_size=n_val,
        random_state=random_state,
        stratify=stratify,
    )
    return np.sort(fit_trials), np.sort(val_trials)


@dataclass
class FoldSplit:
    fold_id: int
    train_trial_ids: np.ndarray
    val_trial_ids: np.ndarray
    test_trial_ids: np.ndarray


def get_subject_dependent_folds(
    all_labels: Sequence[int],
    k_folds: int = 5,
    seed: int = 42,
    val_ratio: float = 0.2,
) -> List[FoldSplit]:
    all_labels = np.asarray(all_labels, dtype=np.int64)
    all_trials = np.arange(len(all_labels), dtype=np.int64)
    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=seed)

    folds: List[FoldSplit] = []
    for fold_id, (fit_idx, test_idx) in enumerate(skf.split(all_trials, all_labels), start=1):
        cv_train_trials = all_trials[fit_idx]
        cv_train_labels = all_labels[fit_idx]
        train_trials, val_trials = split_val_from_train(
            cv_train_trials,
            cv_train_labels,
            val_ratio=val_ratio,
            random_state=seed + fold_id,
        )
        test_trials = all_trials[test_idx]
        assert_disjoint_splits(train_trials, val_trials, test_trials)
        folds.append(
            FoldSplit(
                fold_id=fold_id,
                train_trial_ids=train_trials,
                val_trial_ids=val_trials,
                test_trial_ids=test_trials,
            )
        )
    return folds


def get_loso_split(
    all_labels: Sequence[int],
    heldout_session: int,
    num_sessions: int = 3,
    trials_per_session: int = TRIALS_PER_SESSION,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> FoldSplit:
    if not (0 <= heldout_session < num_sessions):
        raise ValueError(f"heldout_session must be in [0, {num_sessions - 1}], got {heldout_session}")

    all_labels = np.asarray(all_labels, dtype=np.int64)
    test_trials = session_trial_ids(heldout_session, trials_per_session)
    train_pool = np.concatenate(
        [session_trial_ids(s, trials_per_session) for s in range(num_sessions) if s != heldout_session]
    )
    train_pool_labels = all_labels[train_pool]
    train_trials, val_trials = split_val_from_train(
        train_pool,
        train_pool_labels,
        val_ratio=val_ratio,
        random_state=seed,
    )
    assert_loso_session_isolation(
        train_trials,
        val_trials,
        test_trials,
        test_session=heldout_session,
        trials_per_session=trials_per_session,
    )
    return FoldSplit(
        fold_id=heldout_session + 1,
        train_trial_ids=train_trials,
        val_trial_ids=val_trials,
        test_trial_ids=test_trials,
    )
