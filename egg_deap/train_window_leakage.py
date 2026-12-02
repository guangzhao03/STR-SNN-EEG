import argparse
import time
import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from spikingjelly.clock_driven import functional

from model import eeg_spikformer_str
# from model import EEGDEMLP
from eeg_dataset import DEAPDataset


def collate_by_trial(batch, max_windows_per_trial=4, seed=None):
    """
    ✅ Trial-agg 训练用的 collate：
    - 按 tid 分组
    - 每个 trial 最多采样 max_windows_per_trial 个窗口（随机采样）
    返回：groups = [(X_tid, y_tid, tid), ...]
    """
    if seed is not None:
        rs = np.random.RandomState(seed)
    else:
        rs = None

    trial_dict = {}
    for x, y, tid in batch:
        tid = int(tid)
        if tid not in trial_dict:
            trial_dict[tid] = {'xs': [], 'y': int(y)}
        trial_dict[tid]['xs'].append(x)

    groups = []
    for tid, item in trial_dict.items():
        xs = item['xs']
        y = item['y']

        if len(xs) > max_windows_per_trial:
            if rs is None:
                idx = np.random.choice(len(xs), size=max_windows_per_trial, replace=False)
            else:
                idx = rs.choice(len(xs), size=max_windows_per_trial, replace=False)
            xs = [xs[i] for i in idx]

        X = torch.stack(xs, dim=0)  # [W, C, T]
        y = torch.tensor(y, dtype=torch.long)
        tid = torch.tensor(tid, dtype=torch.long)
        groups.append((X, y, tid))

    return groups


def parse_args():
    parser = argparse.ArgumentParser(description='Train Spikformer on DEAP EEG Data (Trial-CV + Checkpoint)')
    parser.add_argument('--data_dir', type=str, default='./data/deap')
    parser.add_argument('--subject_id', type=int, default=1, help='1..32')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--label_type', type=str, default='valence', choices=['valence', 'arousal'])
    parser.add_argument('--window_size', type=int, default=128)
    parser.add_argument('--overlap', type=int, default=64)
    parser.add_argument('--keep_rate', type=float, default=1.0,
                        help='STR-Pruner keep rate in SparseBlock, e.g. 1.0/0.75/0.5/0.25')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=4)

    parser.add_argument('--max_windows_per_trial', type=int, default=4,
                        help='max windows sampled per trial in trial-aggregated training')
    parser.add_argument('--train_topk_ratio', type=float, default=0.5,
                        help='TopK ratio used in TRAIN aggregation (label-guided)')
    parser.add_argument('--eval_topk_ratio', type=float, default=0.5,
                        help='TopK ratio used in EVAL aggregation (label-free confidence)')

    # 标准化开关
    parser.add_argument('--normalize', action='store_true')
    parser.add_argument('--no_normalize', action='store_true')

    # ✅ CV 和 checkpoint
    parser.add_argument('--k_folds', type=int, default=5)
    parser.add_argument('--save_dir', type=str, default='./checkpoints')
    parser.add_argument('--patience', type=int, default=10, help='early stopping patience (by trial acc)')

    # ✅ 新增：划分模式（你要的 A/B 对照）
    parser.add_argument(
        '--split_mode', type=str, default='trial', choices=['trial', 'window'],
        help=(
            "trial: 严格 Trial-wise（同一 60s trial 的窗口不会跨 train/test）；"
            "window: 窗口级随机划分（同一 trial 的窗口可能同时出现在 train/test，存在数据泄露假象）"
        )
    )

    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_window_level(model, loader, criterion, device):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0

    for x, y, tid in loader:
        x = x.to(device)  # [B, C, T]
        y = y.to(device)

        logits = model(x)  # [B, 2]
        loss = criterion(logits, y)

        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
        loss_sum += loss.item() * y.numel()

        functional.reset_net(model)

    acc = 100.0 * correct / max(total, 1)
    loss_mean = loss_sum / max(total, 1)
    return loss_mean, acc

def train_one_epoch_window(model, loader, criterion, optimizer, device):
    """
    Window-level training: 直接对每个窗口做分类（最容易体现 window-wise 泄露的虚高）
    """
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for x, y, tid in loader:   # 你的 dataset 返回 (x, y, tid)
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        logits = model(x)      # [B, 2]
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
        total_loss += loss.item() * y.numel()

        # spikingjelly 需要 reset
        functional.reset_net(model)

    return total_loss / max(total, 1), 100.0 * correct / max(total, 1)

@torch.no_grad()
def evaluate_trial_level(model, loader, criterion, device, topk_ratio=1.0):
    """
    ✅ 评估：按 trial 聚合（使用 mean 或 topK mean）
    - topk_ratio=1.0 => trial_mean（你的严格口径）
    - topk_ratio<1.0 => trial_topk（按置信度选 topK）
    """
    model.eval()

    # tid -> list of (logits, y)
    bucket = {}

    total_loss = 0.0
    total_win = 0

    for x, y, tid in loader:
        x = x.to(device)
        y = y.to(device)
        tid = tid.cpu().numpy().astype(int)

        logits = model(x)  # [B, 2]
        loss = criterion(logits, y)

        total_loss += loss.item() * y.numel()
        total_win += y.numel()

        logits_cpu = logits.detach().cpu()
        y_cpu = y.detach().cpu()

        for i in range(len(tid)):
            t = int(tid[i])
            if t not in bucket:
                bucket[t] = {'logits': [], 'y': int(y_cpu[i])}
            bucket[t]['logits'].append(logits_cpu[i])

        functional.reset_net(model)

    # trial aggregation
    correct_trials = 0
    n_trials = len(bucket)

    for t, item in bucket.items():
        logits_list = item['logits']  # list of [2]
        y_true = item['y']

        L = torch.stack(logits_list, dim=0)  # [W, 2]
        prob = torch.softmax(L, dim=1)[:, 1]  # 取 class-1 的概率当置信度

        if topk_ratio >= 1.0:
            sel = torch.arange(L.shape[0])
        else:
            k = max(1, int(np.ceil(L.shape[0] * topk_ratio)))
            _, idx = torch.topk(prob, k=k, largest=True)
            sel = idx

        agg = L[sel].mean(dim=0)  # [2]
        pred = int(torch.argmax(agg).item())
        if pred == y_true:
            correct_trials += 1

    acc_trial = 100.0 * correct_trials / max(n_trials, 1)
    loss_mean = total_loss / max(total_win, 1)
    return loss_mean, acc_trial, n_trials


def train_one_epoch_trial_agg(model, loader, criterion, optimizer, device, topk_ratio=0.5):
    """
    ✅ 训练：trial-aggregated
    loader 返回 groups = [(X_tid, y_tid, tid), ...]
    X_tid: [W, C, T]
    训练时用 label-guided topK（按真类概率选 topK）
    """
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for groups in loader:
        optimizer.zero_grad()

        batch_logits = []
        batch_y = []

        for X, y, tid in groups:
            X = X.to(device)  # [W, C, T]
            y = y.to(device)

            logits_w = model(X)  # [W, 2]
            prob_true = torch.softmax(logits_w, dim=1)[:, y.item()]  # [W]

            if topk_ratio >= 1.0:
                sel = torch.arange(logits_w.shape[0], device=device)
            else:
                k = max(1, int(np.ceil(logits_w.shape[0] * topk_ratio)))
                _, idx = torch.topk(prob_true, k=k, largest=True)
                sel = idx

            logits_trial = logits_w[sel].mean(dim=0, keepdim=True)  # [1,2]
            batch_logits.append(logits_trial)
            batch_y.append(y.view(1))

            functional.reset_net(model)

        logits = torch.cat(batch_logits, dim=0)  # [B_trials,2]
        y_true = torch.cat(batch_y, dim=0)       # [B_trials]

        loss = criterion(logits, y_true)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y_true.numel()

        pred = logits.argmax(dim=1)
        correct += (pred == y_true).sum().item()
        total += y_true.numel()

    acc = 100.0 * correct / max(total, 1)
    loss_mean = total_loss / max(total, 1)
    return loss_mean, acc


def save_checkpoint(path, model, optimizer, scheduler, epoch, metrics, args, fold_id, train_trials, test_trials):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'scheduler_state': scheduler.state_dict() if scheduler is not None else None,
            'epoch': epoch,
            'metrics': metrics,
            'args': vars(args),
            'fold_id': fold_id,
            'train_trials': list(map(int, train_trials)),
            'test_trials': list(map(int, test_trials)),
        },
        path
    )


def build_folds_stratified(data_file: str, label_type: str, k: int, seed: int):
    """
    ✅ Stratified K-Fold on TRIALS (0..39):
    返回: list[np.ndarray]，每个元素是该 fold 的 test trial ids
    """
    import pickle

    with open(data_file, 'rb') as f:
        raw = pickle.load(f, encoding='latin1')

    labels = raw['labels']  # (40, 4)
    label_idx = 0 if label_type == 'valence' else 1
    y = (labels[:, label_idx] >= 5.0).astype(np.int64)  # (40,)

    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]

    rs = np.random.RandomState(seed)
    rs.shuffle(idx0)
    rs.shuffle(idx1)

    folds0 = np.array_split(idx0, k)
    folds1 = np.array_split(idx1, k)

    folds = []
    for i in range(k):
        test_i = np.concatenate([folds0[i], folds1[i]], axis=0)
        rs.shuffle(test_i)
        folds.append(test_i.astype(np.int64))

    return folds


def build_folds_window_stratified(y_windows: np.ndarray, k: int, seed: int):
    """
    ✅ Stratified K-Fold on WINDOWS (not trials!)
    - window 级别分层划分，会导致同一 trial 的窗口同时出现在 train/test（= 泄露假象）
    返回: list[np.ndarray]，每个元素是该 fold 的 test window indices
    """
    y = np.asarray(y_windows, dtype=np.int64)
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]

    rs = np.random.RandomState(seed)
    rs.shuffle(idx0)
    rs.shuffle(idx1)

    folds0 = np.array_split(idx0, k)
    folds1 = np.array_split(idx1, k)

    folds = []
    for i in range(k):
        test_i = np.concatenate([folds0[i], folds1[i]], axis=0)
        rs.shuffle(test_i)
        folds.append(test_i.astype(np.int64))
    return folds


def run_one_fold(args, device, data_file, fold_id, test_trials, all_trials, normalize):
    train_trials = np.array([t for t in all_trials if t not in set(test_trials)], dtype=np.int64)

    dataset_train = DEAPDataset(
        data_file=data_file,
        window_size=args.window_size,
        overlap=args.overlap,
        label_type=args.label_type,
        normalize=normalize,
        selected_trials=train_trials,   # ✅ fold 指定
        use_bands=False
    )
    dataset_eval = DEAPDataset(
        data_file=data_file,
        window_size=args.window_size,
        overlap=args.overlap,
        label_type=args.label_type,
        normalize=normalize,
        selected_trials=test_trials,    # ✅ fold 指定
        use_bands=False
    )

    loader_train = DataLoader(
        dataset_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=lambda b: collate_by_trial(b, max_windows_per_trial=args.max_windows_per_trial)
    )

    loader_eval = DataLoader(
        dataset_eval, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    model = eeg_spikformer_str(
        pretrained=False,
        in_channels=32,
        window_size=args.window_size,
        keep_rate=args.keep_rate
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_trial_acc = -1.0
    best_window_acc = -1.0
    best_epoch = 0
    bad_epochs = 0

    # best_window_acc = -1.0
    # best_epoch = 0
    # bad_epochs = 0

    ckpt_path = os.path.join(
        args.save_dir,
        f"sub{args.subject_id:02d}_{args.label_type}_fold{fold_id}_best.pth"
    )

    print(f"\n===== Fold {fold_id}/{args.k_folds} =====")
    print(f"Train trials: {len(train_trials)} | Test trials: {len(test_trials)}")
    print(f"Train windows: {len(dataset_train)} | Test windows: {len(dataset_eval)}")
    print(f"Checkpoint: {ckpt_path}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc_t = train_one_epoch_trial_agg(
            model, loader_train, criterion, optimizer, device,
            topk_ratio=args.train_topk_ratio
        )

        val_loss_w, val_acc_w = evaluate_window_level(model, loader_eval, criterion, device)

        # ✅ trial_mean（严格口径）
        val_loss_t_mean, val_acc_t_mean, n_trials = evaluate_trial_level(
            model, loader_eval, criterion, device, topk_ratio=1.0
        )

        # ✅ trial_topk
        val_loss_t_topk, val_acc_t_topk, _ = evaluate_trial_level(
            model, loader_eval, criterion, device, topk_ratio=args.eval_topk_ratio
        )
        scheduler.step()

        improved = val_acc_t_mean > best_trial_acc
        if improved:
            best_trial_acc = val_acc_t_mean
            best_window_acc = max(best_window_acc, val_acc_w)
            best_epoch = epoch
            bad_epochs = 0

            metrics = {
                'train_loss': train_loss,
                'train_acc_trial': train_acc_t,
                'val_loss_win': val_loss_w,
                'val_acc_win': val_acc_w,
                'val_loss_trial_mean': val_loss_t_mean,
                'val_acc_trial_mean': val_acc_t_mean,
                'val_loss_trial_topk': val_loss_t_topk,
                'val_acc_trial_topk': val_acc_t_topk,
                'n_trials': n_trials,
            }
            save_checkpoint(
                ckpt_path, model, optimizer, scheduler,
                epoch, metrics, args, fold_id, train_trials, test_trials
            )
        else:
            bad_epochs += 1

        dt = time.time() - t0
        kept = float(getattr(model, "last_kept_ratio", 1.0))
        print(
            f"Epoch [{epoch}/{args.epochs}] {dt:.2f}s | "
            f"Kept: {kept:.3f} | "
            f"Train Acc(trial): {train_acc_t:.2f}% | "
            f"Val Acc(win): {val_acc_w:.2f}% | "
            f"Val Acc(trial_mean): {val_acc_t_mean:.2f}% | "
            f"Val Acc(trial_topk): {val_acc_t_topk:.2f}% over {n_trials} trials | "
            f"Best(trial): {best_trial_acc:.2f}% @ epoch {best_epoch} | "
            f"Patience: {bad_epochs}/{args.patience}"
        )

        if bad_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch} (no trial-acc improvement for {args.patience} epochs).")
            break

    return best_trial_acc, best_epoch, ckpt_path


def run_one_fold_window_split(args, device, dataset_all, fold_id, test_win_idx, all_win_idx):
    """
    ✅ 对照实验 A：窗口级随机划分（Window-wise）
    - train/test 在 window index 上互补
    - 同一 trial 的窗口可能同时落到 train/test —— 用于展示“数据泄露导致虚高”
    """
    from torch.utils.data import Subset

    test_win_idx = np.asarray(test_win_idx, dtype=np.int64)
    test_set = set(map(int, test_win_idx.tolist()))
    train_win_idx = np.asarray([i for i in all_win_idx if int(i) not in test_set], dtype=np.int64)

    dataset_train = Subset(dataset_all, train_win_idx.tolist())
    dataset_eval = Subset(dataset_all, test_win_idx.tolist())

    # 泄露检查：train/test 共享的 trial_id 数量
    train_tids = set(map(int, dataset_all.trial_ids[train_win_idx]))
    test_tids = set(map(int, dataset_all.trial_ids[test_win_idx]))
    overlap_tids = sorted(list(train_tids.intersection(test_tids)))

    loader_train = DataLoader(
        dataset_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False
        # collate_fn=lambda b: collate_by_trial(b, max_windows_per_trial=args.max_windows_per_trial)
    )

    loader_eval = DataLoader(
        dataset_eval, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    model = eeg_spikformer_str(
        pretrained=False,
        in_channels=32,
        window_size=args.window_size,
        keep_rate=args.keep_rate
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # best_trial_acc = -1.0
    # best_epoch = 0
    # bad_epochs = 0
    best_window_acc = -1.0
    best_epoch = 0
    bad_epochs = 0

    ckpt_path = os.path.join(
        args.save_dir,
        f"sub{args.subject_id:02d}_{args.label_type}_WINDOW_fold{fold_id}_best.pth"
    )

    print(f"\n===== WINDOW-wise Fold {fold_id}/{args.k_folds} =====")
    print(f"Train windows: {len(dataset_train)} | Test windows: {len(dataset_eval)}")
    print(f"Leakage check (shared trial_ids train/test): {len(overlap_tids)} / 40")
    if len(overlap_tids) > 0:
        print(f"Shared trial_ids example: {overlap_tids[:10]}")
    print(f"Checkpoint: {ckpt_path}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc_w = train_one_epoch_window(
    model, loader_train, criterion, optimizer, device
    )

        val_loss_w, val_acc_w = evaluate_window_level(model, loader_eval, criterion, device)

        val_loss_t_mean, val_acc_t_mean, n_trials = evaluate_trial_level(
            model, loader_eval, criterion, device, topk_ratio=1.0
        )

        val_loss_t_topk, val_acc_t_topk, _ = evaluate_trial_level(
            model, loader_eval, criterion, device, topk_ratio=args.eval_topk_ratio
        )

        scheduler.step()

        improved = val_acc_w > best_window_acc
        if improved:
            best_window_acc = val_acc_w
            best_epoch = epoch
            bad_epochs = 0

            metrics = {
            'train_loss': train_loss,
            'train_acc_win': train_acc_w,   # ✅ 改这里
            'val_loss_win': val_loss_w,
            'val_acc_win': val_acc_w,
            'val_loss_trial_mean': val_loss_t_mean,
            'val_acc_trial_mean': val_acc_t_mean,
            'val_loss_trial_topk': val_loss_t_topk,
            'val_acc_trial_topk': val_acc_t_topk,
            'n_trials': n_trials,
            'shared_trial_ids_train_test': overlap_tids,
            }
            save_checkpoint(
                ckpt_path, model, optimizer, scheduler,
                epoch, metrics, args, fold_id,
                train_trials=sorted(list(train_tids)),
                test_trials=sorted(list(test_tids)),
            )
        else:
            bad_epochs += 1

        dt = time.time() - t0
        kept = float(getattr(model, "last_kept_ratio", 1.0))
        print(
            f"Epoch [{epoch}/{args.epochs}] {dt:.2f}s | "
            f"Kept: {kept:.3f} | "
            f"Train Acc(win): {train_acc_w:.2f}% | "
            f"Val Acc(win): {val_acc_w:.2f}% | "
            f"Val Acc(trial_mean): {val_acc_t_mean:.2f}% | "
            f"Val Acc(trial_topk): {val_acc_t_topk:.2f}% over {n_trials} trials | "
            # f"Best(trial): {best_trial_acc:.2f}% @ epoch {best_epoch} | "
            f"Best(win): {best_window_acc:.2f}% @ epoch {best_epoch} | "
            f"Patience: {bad_epochs}/{args.patience}"
        )

        if bad_epochs >= args.patience:
            # print(f"Early stopping at epoch {epoch} (no trial-acc improvement for {args.patience} epochs).")
            print(f"Early stopping at epoch {epoch} (no win-acc improvement for {args.patience} epochs).")
            break

    return best_window_acc, best_epoch, ckpt_path


def main():
    args = parse_args()

    normalize = True
    if args.no_normalize:
        normalize = False
    elif args.normalize:
        normalize = True

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    file_name = f"s{args.subject_id:02d}.dat"
    data_file = os.path.join(args.data_dir, file_name)
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"找不到数据文件: {data_file}")

    print(f"--- Subject: {file_name} | Device: {device} | Task: {args.label_type} | Normalize: {normalize} ---")
    os.makedirs(args.save_dir, exist_ok=True)

    num_trials = 40  # DEAP 每被试通常 40 trials
    all_trials = np.arange(num_trials, dtype=np.int64)

    if args.split_mode == 'trial':
        # ====== 严格 Trial-wise（你现在的默认）======
        folds = build_folds_stratified(
            data_file=data_file, label_type=args.label_type, k=args.k_folds, seed=args.seed
        )

        # 可选：检查每折 test 的标签分布（0/1）
        import pickle
        with open(data_file, 'rb') as f:
            raw = pickle.load(f, encoding='latin1')
        labels = raw['labels']
        label_idx = 0 if args.label_type == 'valence' else 1
        y_all = (labels[:, label_idx] >= 5.0).astype(np.int64)

        for i, t in enumerate(folds, start=1):
            y = y_all[t]
            print(f"Fold {i} test label count: 0->{(y==0).sum()} | 1->{(y==1).sum()} | total={len(t)}")

        dataset_all = None
        all_win_idx = None

    else:
        # ====== 对照实验 A：窗口级随机划分（Window-wise，会产生 trial 泄露）======
        dataset_all = DEAPDataset(
            data_file=data_file,
            window_size=args.window_size,
            overlap=args.overlap,
            label_type=args.label_type,
            normalize=normalize,
            selected_trials=all_trials,   # 全 40 个 trial 全部滑窗
            use_bands=False
        )
        all_win_idx = np.arange(len(dataset_all), dtype=np.int64)
        folds = build_folds_window_stratified(
            y_windows=np.asarray(dataset_all.y_data, dtype=np.int64),
            k=args.k_folds,
            seed=args.seed
        )

        for i, widx in enumerate(folds, start=1):
            y = np.asarray(dataset_all.y_data, dtype=np.int64)[widx]
            print(f"WINDOW Fold {i} test label count: 0->{(y==0).sum()} | 1->{(y==1).sum()} | total={len(widx)}")

    fold_best_accs = []
    fold_best_epochs = []
    fold_ckpts = []

    for fold_id, test_idx in enumerate(folds, start=1):
        if args.split_mode == 'trial':
            best_acc, best_epoch, ckpt_path = run_one_fold(
                args, device, data_file, fold_id, test_idx, all_trials, normalize
            )
        else:
            best_acc, best_epoch, ckpt_path = run_one_fold_window_split(
                args, device, dataset_all, fold_id, test_idx, all_win_idx
            )

        fold_best_accs.append(best_acc)
        fold_best_epochs.append(best_epoch)
        fold_ckpts.append(ckpt_path)

    accs = np.array(fold_best_accs, dtype=np.float32)
    print("\n===== CV Summary =====")
    for i, (a, e, p) in enumerate(zip(fold_best_accs, fold_best_epochs, fold_ckpts), start=1):
        print(f"Fold {i}: Best Window Acc = {a:.2f}% @ epoch {e} | ckpt: {p}")
    # print(f"Mean Best Trial Acc: {accs.mean():.2f}% | Std: {accs.std(ddof=1) if len(accs)>1 else 0.0:.2f}%")
    print(f"Mean Best Window Acc: {accs.mean():.2f}% | Std: {accs.std(ddof=1) if len(accs)>1 else 0.0:.2f}%")


if __name__ == '__main__':
    main()