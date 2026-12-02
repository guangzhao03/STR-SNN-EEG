import argparse
import time
import os
import random
import json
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
        # 让采样可复现（可选）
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

        # ✅ 采样限制
        if max_windows_per_trial is not None and len(xs) > max_windows_per_trial:
            if rs is None:
                idx = torch.randperm(len(xs))[:max_windows_per_trial].tolist()
            else:
                idx = rs.choice(len(xs), size=max_windows_per_trial, replace=False).tolist()
            xs = [xs[i] for i in idx]

        X = torch.stack(xs, dim=0)  # [n, C, L]
        y = torch.tensor(item['y'], dtype=torch.long)
        groups.append((X, y, torch.tensor(tid, dtype=torch.long)))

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
    parser.add_argument('--T', type=int, default=4, help='spiking time steps')
    parser.add_argument('--max_windows_per_trial', type=int, default=4,
                    help='max windows sampled per trial in trial-aggregated training')
    parser.add_argument('--train_topk_ratio', type=float, default=0.5,
                help='TopK ratio used in TRAIN aggregation (label-free confidence)')
    parser.add_argument('--eval_topk_ratio', type=float, default=0.5,
                    help='TopK ratio used in EVAL aggregation (label-free confidence)')
    # 标准化开关
    parser.add_argument('--normalize', action='store_true')
    parser.add_argument('--no_normalize', action='store_true')

    # ✅ 新增：CV 和 checkpoint
    parser.add_argument('--k_folds', type=int, default=5)
    parser.add_argument('--save_dir', type=str, default='./checkpoints')
    parser.add_argument('--patience', type=int, default=10, help='early stopping patience (by trial acc)')
    parser.add_argument('--selection_name', type=str, default='default',
                        help='custom tag for experiment summary naming, e.g. micro_mean / dual')



    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch_trial_agg(model, dataloader, criterion, optimizer, device,topk_ratio=0.5):
    """
    ✅ Trial-aggregated training (FAST):
    - dataloader 每次返回 groups = [(X_tid, y_tid, tid), ...]
    - 但不再对每个 tid 循环 forward
    - 而是把所有窗口拼起来一次 forward，然后按 tid 聚合成 trial logits
    """
    model.train()
    total_loss = 0.0
    total_trials = 0
    correct_trials = 0

    for groups in dataloader:
        optimizer.zero_grad(set_to_none=True)

        # 1) 拼接所有 trial 的窗口，形成一个大 batch
        X_all = []
        sizes = []          # 每个 trial 有多少窗口
        y_trials = []       # 每个 trial 的标签
        for X_tid, y_tid, _tid in groups:
            sizes.append(X_tid.size(0))
            X_all.append(X_tid)
            y_trials.append(int(y_tid))

        X_all = torch.cat(X_all, dim=0).to(device)                 # [sum_windows, C, L]
        y_trials = torch.tensor(y_trials, dtype=torch.long).to(device)  # [n_trials]

        # 2) 一次 forward 得到所有窗口 logits
        logits_w = model(X_all)   # [sum_windows, num_classes]

        # ✅ reset 一次就够（batch 维不会串）
        functional.reset_net(model)

        # 3) 按 trial 聚合窗口 logits -> trial logits
        trial_logits_list = []
        start = 0
        # for n in sizes:
        #     # trial_logits = logits_w[start:start+n].mean(dim=0, keepdim=True)  # [1, num_classes]
        #     # logits_seg: [n_windows, num_classes]
        #     logits_seg = logits_w[start:start+n]

        #     # 用窗口的置信度做评分：max softmax prob
        #     conf = logits_seg.softmax(dim=1).max(dim=1).values  # [n_windows]

        #     k = max(1, int(0.25 * logits_seg.size(0)))  # 取 top 25% 窗口（你也可以试 10%/30%）
        #     topk_idx = torch.topk(conf, k=k, largest=True).indices
        #     trial_logits = logits_seg[topk_idx].mean(dim=0, keepdim=True)  # [1, num_classes]
        #     trial_logits_list.append(trial_logits)
        #     start += n
        # topk_ratio = 0.5
        for i, n in enumerate(sizes):
            logits_seg = logits_w[start:start+n]          # [n_windows, num_classes]

            probs = logits_seg.softmax(dim=1)             # [n_windows, num_classes]
            yi = int(y_trials[i].item())                  # ✅ 当前 trial 的真标签（0/1）
            # conf = probs[:, yi]                           # ✅ 用真标签概率作为置信度 [n_windows]
            conf = probs.max(dim=1).values

            k = max(1, int(topk_ratio * logits_seg.size(0)))
            topk_idx = torch.topk(conf, k=k, largest=True).indices
            trial_logits = logits_seg[topk_idx].mean(dim=0, keepdim=True)  # [1, num_classes]
            trial_logits_list.append(trial_logits)

            start += n
        trial_logits = torch.cat(trial_logits_list, dim=0)  # [n_trials, num_classes]

        # 4) trial-level loss
        loss = criterion(trial_logits, y_trials)
        loss.backward()
        optimizer.step()
        functional.reset_net(model)
        # 5) 统计 trial-level train acc
        total_loss += loss.item() * y_trials.size(0)
        total_trials += y_trials.size(0)
        pred = trial_logits.argmax(dim=1)
        correct_trials += (pred == y_trials).sum().item()

    avg_loss = total_loss / max(total_trials, 1)
    acc_trial = 100.0 * correct_trials / max(total_trials, 1)
    return avg_loss, acc_trial

@torch.no_grad()
def evaluate_window_level(model, dataloader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for inputs, targets, _trial_ids in dataloader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        functional.reset_net(model)

        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate_trial_level(model, dataloader, criterion, device, topk_ratio=1.0):
    """
    topk_ratio=1.0 -> 等价于全窗口平均（你当前行为）
    topk_ratio<1.0 -> 无标签 Top-K 推理：按 max prob 选 topK 窗口平均
    """
    model.eval()
    total_loss = 0.0
    total_windows = 0

    trial_logits = {}   # tid -> list[tensor(num_classes)]
    trial_label = {}    # tid -> int

    for inputs, targets, trial_ids in dataloader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        trial_ids = trial_ids.to(device)

        logits = model(inputs)                 # [B, num_classes]
        loss = criterion(logits, targets)

        functional.reset_net(model)

        total_loss += loss.item() * inputs.size(0)
        total_windows += inputs.size(0)

        for i in range(logits.size(0)):
            tid = int(trial_ids[i].item())
            if tid not in trial_logits:
                trial_logits[tid] = []
                trial_label[tid] = int(targets[i].item())
            trial_logits[tid].append(logits[i].detach().clone())

    correct = 0
    total_trials = len(trial_logits)

    for tid, logit_list in trial_logits.items():
        x = torch.stack(logit_list, dim=0)  # [n_windows, num_classes]

        # --- 无标签 Top-K 推理（按 max softmax prob 选） ---
        if topk_ratio < 1.0:
            probs = x.softmax(dim=1)
            conf = probs.max(dim=1).values               # [n_windows]
            k = max(1, int(topk_ratio * x.size(0)))
            topk_idx = torch.topk(conf, k=k, largest=True).indices
            avg_logits = x[topk_idx].mean(dim=0)
        else:
            avg_logits = x.mean(dim=0)

        pred = int(avg_logits.argmax().item())
        gt = trial_label[tid]
        correct += int(pred == gt)

    trial_acc = 100.0 * correct / max(total_trials, 1)
    avg_loss = total_loss / max(total_windows, 1)
    return avg_loss, trial_acc, total_trials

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
    - 先读该被试 40 个 trial 的二分类标签（valence/arousal >= 5）
    - 对 0/1 两组分别打乱并切成 k 份
    - 每个 fold 的 test = (该 fold 的 0 类那份) ∪ (该 fold 的 1 类那份)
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
        rs.shuffle(test_i)  # 可选：打乱一下 test trial 顺序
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
    # drop_last=True,
    drop_last=False,
    # collate_fn=collate_by_trial   # ✅ 新增
    collate_fn=lambda b: collate_by_trial(b, max_windows_per_trial=args.max_windows_per_trial)
    )

    loader_eval = DataLoader(
        dataset_eval, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    # model = eeg_spikformer_str(pretrained=False).to(device)
    # model = eeg_spikformer_str(pretrained=False, window_size=args.window_size).to(device)
    # model = eeg_spikformer_str(in_dim=32*4, hidden=256, num_classes=2, dropout=0.2).to(device)
    model = eeg_spikformer_str(
    pretrained=False,
    in_channels=32,            # ✅ 128
    window_size=args.window_size,
    keep_rate=args.keep_rate,
    T=args.T
).to(device)
    criterion = nn.CrossEntropyLoss()
    # criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_trial_acc = -1.0          # 用于 early stopping / model selection（按 meanpool）
    best_trial_topk_acc = -1.0     # 记录该 best checkpoint 对应的 topk acc
    best_window_acc = -1.0
    best_epoch = 0
    bad_epochs = 0
    best_metrics = None

    ckpt_path = os.path.join(
    args.save_dir,
        (
        f"sub{args.subject_id:02d}_"
        f"{args.label_type}_"
        f"fold{fold_id}_"
        f"kr{args.keep_rate:.2f}_"
        f"trainTop{args.train_topk_ratio:.2f}_"
        f"evalTop{args.eval_topk_ratio:.2f}_"
        f"{args.selection_name}_best.pth"
        )
    )

    print(f"\n===== Fold {fold_id}/{args.k_folds} =====")
    print(f"Train trials: {len(train_trials)} | Test trials: {len(test_trials)}")
    print(f"Train windows: {len(dataset_train)} | Test windows: {len(dataset_eval)}")
    print(f"Checkpoint: {ckpt_path}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # train_loss, train_acc_w = train_one_epoch_trial_agg(model, loader_train, criterion, optimizer, device)
        # train_loss, train_acc_t = train_one_epoch_trial_agg(model, loader_train, criterion, optimizer, device)
        train_loss, train_acc_t = train_one_epoch_trial_agg(
        model, loader_train, criterion, optimizer, device,
        topk_ratio=args.train_topk_ratio
        )

        # val_loss_w, val_acc_w = evaluate_window_level(model, loader_eval, criterion, device)
        # val_loss_t, val_acc_t, n_trials = evaluate_trial_level(model, loader_eval, criterion, device)
        val_loss_w, val_acc_w = evaluate_window_level(model, loader_eval, criterion, device)

        # ✅ trial_mean（和你现在一致）
        val_loss_t_mean, val_acc_t_mean, n_trials = evaluate_trial_level(
            model, loader_eval, criterion, device, topk_ratio=1.0
        )

        # ✅ trial_topk（推理用：不依赖标签，按 max prob 选 topK）
        val_loss_t_topk, val_acc_t_topk, _ = evaluate_trial_level(
            model, loader_eval, criterion, device, topk_ratio=args.eval_topk_ratio
        )
        scheduler.step()

        improved = val_acc_t_mean > best_trial_acc
        if improved:
            best_trial_acc = val_acc_t_mean
            best_trial_topk_acc = val_acc_t_topk
            best_window_acc = val_acc_w
            best_epoch = epoch
            bad_epochs = 0

            best_metrics = {
                'train_loss': float(train_loss),
                'train_acc_trial': float(train_acc_t),
                'val_loss_win': float(val_loss_w),
                'val_acc_win': float(val_acc_w),
                'val_loss_trial_mean': float(val_loss_t_mean),
                'val_acc_trial_mean': float(val_acc_t_mean),
                'val_loss_trial_topk': float(val_loss_t_topk),
                'val_acc_trial_topk': float(val_acc_t_topk),
                'n_trials': int(n_trials),
                'kept_ratio': float(getattr(model, "last_kept_ratio", args.keep_rate)),
            }

            save_checkpoint(
                ckpt_path, model, optimizer, scheduler,
                epoch, best_metrics, args, fold_id, train_trials, test_trials
            )
        else:
            bad_epochs += 1

        dt = time.time() - t0
        kept = float(getattr(model, "last_kept_ratio", 1.0))
        print(
            f"Epoch [{epoch}/{args.epochs}] {dt:.2f}s | "
            f"Kept: {kept:.3f} | "
            # f"Train Acc(win): {train_acc_w:.2f}% | "
            f"Train Acc(trial): {train_acc_t:.2f}% | "
            f"Val Acc(win): {val_acc_w:.2f}% | "
            # f"Val Acc(trial): {val_acc_t:.2f}% over {n_trials} trials | "
            f"Val Acc(trial_mean): {val_acc_t_mean:.2f}% | "
            f"Val Acc(trial_topk): {val_acc_t_topk:.2f}% over {n_trials} trials | "
            f"Best(trial): {best_trial_acc:.2f}% @ epoch {best_epoch} | "
            f"Patience: {bad_epochs}/{args.patience}"
        )

        if bad_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch} (no trial-acc improvement for {args.patience} epochs).")
            break

    if best_metrics is None:
        best_metrics = {
            'train_loss': None,
            'train_acc_trial': None,
            'val_loss_win': None,
            'val_acc_win': None,
            'val_loss_trial_mean': None,
            'val_acc_trial_mean': float(best_trial_acc),
            'val_loss_trial_topk': None,
            'val_acc_trial_topk': float(best_trial_topk_acc),
            'n_trials': 0,
            'kept_ratio': float(getattr(model, "last_kept_ratio", args.keep_rate)),
        }

    return {
        'fold_id': int(fold_id),
        'best_epoch': int(best_epoch),
        'ckpt_path': ckpt_path,
        'best_val_acc_trial_mean': float(best_trial_acc),
        'best_val_acc_trial_topk': float(best_trial_topk_acc),
        'best_val_acc_win': float(best_window_acc),
        'metrics': best_metrics,
        'train_trials': list(map(int, train_trials)),
        'test_trials': list(map(int, test_trials)),
    }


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

    folds = build_folds_stratified(data_file=data_file, label_type=args.label_type, k=args.k_folds, seed=args.seed)
    # ===== 可选：检查每折 test 的标签分布（0/1）=====
    import pickle
    with open(data_file, 'rb') as f:
        raw = pickle.load(f, encoding='latin1')
    labels = raw['labels']
    label_idx = 0 if args.label_type == 'valence' else 1
    y_all = (labels[:, label_idx] >= 5.0).astype(np.int64)

    for i, t in enumerate(folds, start=1):
        y = y_all[t]
        print(f"Fold {i} test label count: 0->{(y==0).sum()} | 1->{(y==1).sum()} | total={len(t)}")
    # ==============================================

    fold_results = []

    for fold_id, test_trials in enumerate(folds, start=1):
        fold_result = run_one_fold(
            args, device, data_file, fold_id, test_trials, all_trials, normalize
        )
        fold_results.append(fold_result)

    # ===== 以 meanpool 作为主指标（与你当前 early stopping 一致）=====
    accs_mean = np.array(
        [fr['best_val_acc_trial_mean'] for fr in fold_results],
        dtype=np.float32
    )

    # ===== TopK 作为辅助指标（同一 best checkpoint 对应的 trial_topk）=====
    accs_topk = np.array(
        [fr['best_val_acc_trial_topk'] for fr in fold_results],
        dtype=np.float32
    )

    print("\n===== CV Summary =====")
    for fr in fold_results:
        print(
            f"Fold {fr['fold_id']}: "
            f"Best Trial Acc(mean) = {fr['best_val_acc_trial_mean']:.2f}% | "
            f"Best Trial Acc(topk) = {fr['best_val_acc_trial_topk']:.2f}% | "
            f"epoch = {fr['best_epoch']} | ckpt: {fr['ckpt_path']}"
        )

    mean_acc = float(accs_mean.mean())
    std_acc = float(accs_mean.std(ddof=1) if len(accs_mean) > 1 else 0.0)
    mean_acc_topk = float(accs_topk.mean())
    std_acc_topk = float(accs_topk.std(ddof=1) if len(accs_topk) > 1 else 0.0)

    print(f"Mean Best Trial Acc (meanpool): {mean_acc:.2f}% | Std: {std_acc:.2f}%")
    print(f"Mean Best Trial Acc (topk):     {mean_acc_topk:.2f}% | Std: {std_acc_topk:.2f}%")

    summary = {
        'subject_id': int(args.subject_id),
        'label_type': args.label_type,
        'keep_rate': float(args.keep_rate),
        'train_topk_ratio': float(args.train_topk_ratio),
        'eval_topk_ratio': float(args.eval_topk_ratio),
        'selection_name': args.selection_name,
        'normalize': bool(normalize),
        'seed': int(args.seed),
        'k_folds': int(args.k_folds),
        'subject_cv_mean_acc_meanpool': mean_acc,
        'subject_cv_std_acc_meanpool': std_acc,
        'subject_cv_mean_acc_topk': mean_acc_topk,
        'subject_cv_std_acc_topk': std_acc_topk,
        'fold_results': fold_results,
    }

    summary_path = os.path.join(
        args.save_dir,
        (
            f"summary_sub{args.subject_id:02d}_"
            f"{args.label_type}_"
            f"kr{args.keep_rate:.2f}_"
            f"trainTop{args.train_topk_ratio:.2f}_"
            f"evalTop{args.eval_topk_ratio:.2f}_"
            f"{args.selection_name}.json"
        )
    )

    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Saved subject summary to: {summary_path}")

if __name__ == '__main__':
    main()