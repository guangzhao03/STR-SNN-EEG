import pickle
import numpy as np
import torch
from torch.utils.data import Dataset
def fft_bandpass(x, fs, f_lo, f_hi):
    """
    x: Tensor [C, L]，在最后一维做 FFT
    返回: band-passed 信号 [C, L]（通过频域掩码近似 bandpass）
    """
    L = x.shape[-1]
    X = torch.fft.rfft(x, dim=-1)                    # [C, L//2+1]
    freqs = torch.fft.rfftfreq(L, d=1.0/fs).to(x.device)  # [L//2+1]
    mask = (freqs >= f_lo) & (freqs < f_hi)
    X = X * mask
    xb = torch.fft.irfft(X, n=L, dim=-1)            # [C, L]
    return xb

class DEAPDataset(Dataset):
    def __init__(self, data_file, window_size=128, overlap=64, label_type='valence',
             mode='train', train_ratio=0.8, seed=42, normalize=True, selected_trials=None,use_bands=False, fs=128):
        """
        mode: 'train' 或 'test'，决定当前加载哪些 Trial
        train_ratio: 训练集所占 Trial 的比例 (默认 0.8, 即 32个train, 8个test)
        seed: 随机种子，确保同一个被试的 train/test 划分一致
        normalize: 是否对每个窗口做 per-channel z-score 标准化（强烈建议开启）
        """
        super().__init__()
        self.window_size = window_size
        self.overlap = overlap
        self.normalize = normalize
        self.use_bands = use_bands
        self.fs = fs
        # 4 个经典频带（DEAP 常用）
        self.bands = [(4, 8), (8, 13), (13, 30), (30, 45)]  # theta, alpha, beta, gamma
        # 加载 DEAP 数据
        with open(data_file, 'rb') as f:
            raw_data = pickle.load(f, encoding='latin1')

        # (40 trials, 32 channels, 8064 time points)
        eeg_signals = raw_data['data'][:, :32, :]
        labels = raw_data['labels']

        # 标签二分类
        label_idx = 0 if label_type == 'valence' else 1
        binary_labels = (labels[:, label_idx] >= 5.0).astype(np.int64)

        # Trial-level split
        num_trials = eeg_signals.shape[0]  # 通常 40
        # ✅ 优先：如果传入了 selected_trials（例如来自 K-fold），就直接用它
        if selected_trials is not None:
            selected_indices = np.array(selected_trials, dtype=np.int64)
        else:
            indices = np.random.RandomState(seed).permutation(num_trials)
            split_point = int(num_trials * train_ratio)

            if mode == 'train':
                selected_indices = indices[:split_point]
            elif mode == 'test':
                selected_indices = indices[split_point:]
            else:
                raise ValueError("mode 必须是 'train' 或 'test'")
        selected_signals = eeg_signals[selected_indices]
        selected_labels = binary_labels[selected_indices]

        # 保存“原始 trial id”（0~39），用于 trial-level 聚合评测
        self.selected_trial_ids = selected_indices

        # 滑窗切片，同时记录每个 window 属于哪个 trial
        self.x_data, self.y_data, self.trial_ids = self._sliding_window(
            selected_signals, selected_labels, self.selected_trial_ids
        )

    def _sliding_window(self, eeg_signals, labels, trial_ids):
        x_list, y_list, tid_list = [], [], []
        step = self.window_size - self.overlap
        num_trials = eeg_signals.shape[0]

        for i in range(num_trials):
            signal = eeg_signals[i]
            label = labels[i]
            global_trial_id = int(trial_ids[i])  # 原始 trial 编号（0~39）

            # 去除前3秒基线 (128Hz * 3s = 384)
            signal = signal[:, 384:]

            for start in range(0, signal.shape[1] - self.window_size + 1, step):
                window_data = signal[:, start:start + self.window_size]
                x_list.append(window_data)
                y_list.append(label)
                tid_list.append(global_trial_id)

        return np.array(x_list), np.array(y_list), np.array(tid_list)

    def __len__(self):
        return len(self.x_data)

    def __getitem__(self, idx):
        # x: [32, 128]
        x = torch.tensor(self.x_data[idx], dtype=torch.float32)
        y = torch.tensor(self.y_data[idx], dtype=torch.long)
        tid = torch.tensor(self.trial_ids[idx], dtype=torch.long)

        # ✅ 频带特征：把 32 通道扩展成 32*4 通道
        if self.use_bands:
            x_bands = []
            # 注意：dataset 默认在 CPU 上，FFT 在 CPU 也能跑（L=128 很快）
            for (f_lo, f_hi) in self.bands:
                xb = fft_bandpass(x, fs=self.fs, f_lo=f_lo, f_hi=f_hi)  # [32, L]
                x_bands.append(xb)
            x = torch.cat(x_bands, dim=0)  # [32*4, L] = [128, L]

    #     if self.normalize:
    # # ✅ center-only：去掉直流漂移，但保留能量/幅值差异
    #         x = x - x.mean(dim=-1, keepdim=True)
        if self.normalize:
            mean = x.mean(dim=-1, keepdim=True)
            std = x.std(dim=-1, keepdim=True).clamp_min(1e-6)
            x = (x - mean) / std

        return x, y, tid