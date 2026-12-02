import pickle
import re

import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset

from splits import TRIALS_PER_SESSION, trial_to_session

NUM_BANDS = 5
NUM_CHANNELS = 62
FLAT_DIM = NUM_CHANNELS * NUM_BANDS  # 310


def patch_intervals(window_size=16, kernel=4, stride=2, padding=1):
    """Return list of (start, end) time indices in the window for each patch token."""
    n_tokens = (window_size + 2 * padding - kernel) // stride + 1
    intervals = []
    for i in range(n_tokens):
        start_p = i * stride
        end_p = start_p + kernel
        start = max(0, start_p - padding)
        end = min(window_size, end_p - padding)
        intervals.append((start, end))
    return intervals


def compute_patch_energy(window_flat: np.ndarray, intervals=None) -> np.ndarray:
    """
    window_flat: [310, window_size]
    Returns patch energy E[i] for each token.
    """
    if intervals is None:
        intervals = patch_intervals()
    feat = window_flat.reshape(NUM_CHANNELS, NUM_BANDS, -1)  # [62, 5, L]
    energies = []
    for start, end in intervals:
        patch = feat[:, :, start:end]
        energies.append(np.abs(patch).mean())
    return np.asarray(energies, dtype=np.float32)


def compute_temporal_stability_patch_level(
    trial_windows: list,
    intervals=None,
) -> list:
    """
    trial_windows: list of raw windows [310, L] in temporal order.
    Returns list of temp_stability arrays, each shape [num_tokens].
    """
    if intervals is None:
        intervals = patch_intervals()
    n_tokens = len(intervals)
    n_win = len(trial_windows)
    if n_win == 0:
        return []

    energies = [compute_patch_energy(w, intervals) for w in trial_windows]
    stabilities = []
    for j in range(n_win):
        stab = np.zeros(n_tokens, dtype=np.float32)
        for i in range(n_tokens):
            idxs = []
            for dj in (-1, 0, 1):
                jj = j + dj
                if jj < 0:
                    jj = 0
                elif jj >= n_win:
                    jj = n_win - 1
                idxs.append(energies[jj][i])
            var = np.var(idxs)
            # normalize variance to [0,1] via min-max over the three values spread
            vals = np.array(idxs, dtype=np.float32)
            vmin, vmax = vals.min(), vals.max()
            norm_var = (var / (vmax - vmin + 1e-6)) if vmax > vmin else 0.0
            norm_var = float(np.clip(norm_var, 0.0, 1.0))
            stab[i] = 1.0 - norm_var
        stabilities.append(stab)
    return stabilities


def compute_norm_stats_from_trials(all_trial_feats, trial_ids):
    """Per-channel mean/std from train trials only. Returns (mean, std) shape [310, 1]."""
    trial_ids = np.asarray(trial_ids, dtype=np.int64)
    chunks = [all_trial_feats[t] for t in trial_ids]
    stacked = np.concatenate(chunks, axis=1)  # [310, total_T]
    mean = stacked.mean(axis=1, keepdims=True).astype(np.float32)
    std = stacked.std(axis=1, keepdims=True).astype(np.float32)
    std = np.clip(std, 1e-6, None)
    return mean, std


class DEAPDataset(Dataset):
    def __init__(
        self,
        data_file: str,
        window_size: int = 128,
        overlap: int = 64,
        label_type: str = 'valence',
        normalize: bool = True,
        use_bands: bool = False,
        selected_trials=None
    ):
        self.window_size = window_size
        self.overlap = overlap
        self.label_type = label_type
        self.normalize = normalize
        self.use_bands = use_bands

        self.x_data, self.y_data, self.trial_ids = self._load_data(data_file, selected_trials)

    def _load_data(self, data_file: str, selected_trials=None):
        with open(data_file, 'rb') as f:
            data = pickle.load(f, encoding='latin1')

        eeg = data['data'][:, :32, :]
        labels = data['labels']

        label_idx = 0 if self.label_type == 'valence' else 1
        binary_labels = (labels[:, label_idx] >= 5).astype(np.int64)

        if selected_trials is None:
            selected_trials = np.arange(eeg.shape[0], dtype=np.int64)
        else:
            selected_trials = np.array(selected_trials, dtype=np.int64)

        x_out, y_out, tid_out = [], [], []
        step = self.window_size - self.overlap

        for tid in selected_trials:
            signal = eeg[tid]
            label = binary_labels[tid]
            total_len = signal.shape[1]

            for start in range(0, total_len - self.window_size + 1, step):
                seg = signal[:, start:start + self.window_size]
                x_out.append(seg)
                y_out.append(label)
                tid_out.append(int(tid))

        return np.array(x_out), np.array(y_out), np.array(tid_out)

    def __len__(self):
        return len(self.x_data)

    def __getitem__(self, idx):
        x = torch.tensor(self.x_data[idx], dtype=torch.float32)
        y = torch.tensor(self.y_data[idx], dtype=torch.long)
        tid = torch.tensor(self.trial_ids[idx], dtype=torch.long)

        if self.normalize:
            mean = x.mean(dim=-1, keepdim=True)
            std = x.std(dim=-1, keepdim=True).clamp_min(1e-6)
            x = (x - mean) / std

        return x, y, tid


class SEEDDataset(Dataset):
    """
    Multi-session SEED dataset with train-only normalization and precomputed temporal stability.
    """

    def __init__(
        self,
        data_files,
        label_file,
        window_size=16,
        overlap=8,
        selected_trials=None,
        normalize=True,
        norm_stats=None,
        feature_type="de_LDS",
        flatten_bands=True,
        compute_temp_stability=True,
        return_metadata=True,
    ):
        super().__init__()
        self.window_size = window_size
        self.overlap = overlap
        self.normalize = normalize
        self.norm_stats = norm_stats
        self.feature_type = feature_type
        self.flatten_bands = flatten_bands
        self.compute_temp_stability = compute_temp_stability
        self.return_metadata = return_metadata
        self.intervals = patch_intervals(window_size)

        if self.window_size <= self.overlap:
            raise ValueError("window_size 必须大于 overlap")

        if isinstance(data_files, str):
            data_files = [data_files]

        labels = sio.loadmat(label_file)["label"][0]
        labels = (labels + 1).astype(np.int64)

        all_trial_feats = []
        all_trial_labels = []
        trial_session_ids = []

        pattern = re.compile(rf"^{re.escape(feature_type)}(\d+)$")

        global_trial_idx = 0
        for session_idx, data_file in enumerate(data_files):
            mat_data = sio.loadmat(data_file)

            trial_items = []
            for k in mat_data.keys():
                m = pattern.match(k)
                if m is not None:
                    trial_idx = int(m.group(1))
                    trial_items.append((trial_idx, k))

            trial_items.sort(key=lambda x: x[0])
            trial_keys = [k for _, k in trial_items]

            if len(trial_keys) != len(labels):
                raise ValueError(
                    f"{data_file} 中 {feature_type} 对应 trial 数={len(trial_keys)}，"
                    f"但 label 数={len(labels)}，请检查数据文件。"
                )

            for tid, key in enumerate(trial_keys):
                feat = mat_data[key].astype(np.float32)
                if feat.ndim != 3:
                    raise ValueError(f"{data_file}:{key} 的 shape={feat.shape}，期望 [62,T,5]")

                if self.flatten_bands:
                    feat = np.transpose(feat, (0, 2, 1))
                    feat = feat.reshape(feat.shape[0] * feat.shape[1], feat.shape[2])
                else:
                    feat = feat.mean(axis=2)

                all_trial_feats.append(feat)
                all_trial_labels.append(labels[tid])
                trial_session_ids.append(session_idx)
                global_trial_idx += 1

        self.all_trial_feats = all_trial_feats
        self.all_trial_labels = np.array(all_trial_labels, dtype=np.int64)
        self.trial_session_ids = np.array(trial_session_ids, dtype=np.int64)
        self.num_trials = len(self.all_trial_feats)

        if selected_trials is None:
            selected_trials = np.arange(self.num_trials, dtype=np.int64)
        else:
            selected_trials = np.array(selected_trials, dtype=np.int64)

        self.selected_trial_ids = selected_trials
        self._build_windows(selected_trials)

    def _build_windows(self, selected_trials):
        x_list, y_list, tid_list = [], [], []
        sid_list, wid_list, temp_list = [], [], []
        step = self.window_size - self.overlap

        for tid in selected_trials:
            feat = self.all_trial_feats[tid]
            label = self.all_trial_labels[tid]
            session_id = self.trial_session_ids[tid]
            T_len = feat.shape[1]

            raw_windows = []
            starts = list(range(0, T_len - self.window_size + 1, step))
            for start in starts:
                raw_windows.append(feat[:, start:start + self.window_size])

            if self.compute_temp_stability:
                stabs = compute_temporal_stability_patch_level(raw_windows, self.intervals)
            else:
                stabs = [np.ones(len(self.intervals), dtype=np.float32) for _ in raw_windows]

            for w_idx, (window, stab) in enumerate(zip(raw_windows, stabs)):
                x_list.append(window)
                y_list.append(label)
                tid_list.append(int(tid))
                sid_list.append(int(session_id))
                wid_list.append(w_idx)
                temp_list.append(stab)

        self.x_data = np.array(x_list)
        self.y_data = np.array(y_list, dtype=np.int64)
        self.trial_ids = np.array(tid_list, dtype=np.int64)
        self.session_ids = np.array(sid_list, dtype=np.int64)
        self.window_ids = np.array(wid_list, dtype=np.int64)
        self.temp_stability = np.array(temp_list, dtype=np.float32)

    @staticmethod
    def compute_norm_stats(data_files, label_file, train_trial_ids, feature_type="de_LDS", flatten_bands=True):
        ds = SEEDDataset(
            data_files=data_files,
            label_file=label_file,
            selected_trials=train_trial_ids,
            normalize=False,
            feature_type=feature_type,
            flatten_bands=flatten_bands,
            compute_temp_stability=False,
            return_metadata=False,
        )
        return compute_norm_stats_from_trials(ds.all_trial_feats, train_trial_ids)

    def __len__(self):
        return len(self.x_data)

    def _apply_norm(self, x: torch.Tensor) -> torch.Tensor:
        if not self.normalize:
            return x
        if self.norm_stats is not None:
            mean, std = self.norm_stats
            mean_t = torch.tensor(mean, dtype=x.dtype)
            std_t = torch.tensor(std, dtype=x.dtype)
            return (x - mean_t) / std_t
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True).clamp_min(1e-6)
        return (x - mean) / std

    def __getitem__(self, idx):
        x = torch.tensor(self.x_data[idx], dtype=torch.float32)
        y = torch.tensor(self.y_data[idx], dtype=torch.long)
        tid = torch.tensor(self.trial_ids[idx], dtype=torch.long)
        x = self._apply_norm(x)

        if not self.return_metadata:
            return x, y, tid

        session_id = torch.tensor(self.session_ids[idx], dtype=torch.long)
        window_id = torch.tensor(self.window_ids[idx], dtype=torch.long)
        temp_stab = torch.tensor(self.temp_stability[idx], dtype=torch.float32)
        return x, y, tid, session_id, window_id, temp_stab
