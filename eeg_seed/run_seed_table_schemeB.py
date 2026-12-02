import os
import csv
import time
import math
import json
import torch
import random
import numpy as np
from dataclasses import dataclass, asdict
from typing import List, Dict, Any
from statistics import mean, stdev

# =========================
# 你需要按自己项目改的 import
# =========================
# 例子：
# from models.eeg_spikformer_seed import eeg_spikformer_str
# from train_seed import train_one_fold, evaluate_one_fold, build_dataloaders
# from utils.sops_counter import count_sops_for_model
# from utils.selection import set_selection_strategy
#
# 下面先给占位函数，方便你替换
# =========================


def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(keep_rate: float, selection_strategy: str, device: torch.device):
    """
    你需要改成自己真实的模型构建代码。
    """
    from models.eeg_spikformer_seed import eeg_spikformer_str  # 改成你的路径

    model = eeg_spikformer_str(
        in_channels=310,
        window_size=16,
        num_classes=3,
        keep_rate=keep_rate
    )

    # 如果你的策略是在模型内部控制，这里注入
    inject_selection_strategy(model, selection_strategy)

    model.to(device)
    return model


def inject_selection_strategy(model, selection_strategy: str):
    """
    你要根据项目里实现的选择策略改这里。
    比如：
      - Meanpool only
      - Window TopK
      - Strong Window TopK
    """
    # 建议在 SparseBlock 或 scorer 模块里挂属性
    for m in model.modules():
        if hasattr(m, "selection_strategy"):
            m.selection_strategy = selection_strategy
        if hasattr(m, "use_window_topk"):
            m.use_window_topk = (selection_strategy != "Meanpool only")
        if hasattr(m, "strong_topk"):
            m.strong_topk = (selection_strategy == "Strong Window TopK")


def build_dataloaders_for_fold(fold: int, batch_size: int):
    """
    你需要替换成自己的 SEED dataloader 构建函数。
    返回：
        train_loader, val_loader, test_loader
    """
    from train_seed import build_dataloaders  # 改成你的路径
    return build_dataloaders(fold=fold, batch_size=batch_size)


def train_one_fold(model, train_loader, val_loader, device, epochs, lr, weight_decay):
    """
    你需要替换成自己的训练函数。
    这个函数训练完后返回训练好的 model。
    """
    from train_seed import train_model  # 改成你的路径
    model = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay
    )
    return model


@torch.no_grad()
def evaluate_accuracy(model, test_loader, device):
    """
    返回 test accuracy (%)
    """
    model.eval()
    correct = 0
    total = 0
    for batch in test_loader:
        x, y = batch
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        pred = torch.argmax(logits, dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return 100.0 * correct / max(total, 1)


def reset_spiking_state(model):
    """
    spikingjelly 网络每次 forward 前最好 reset。
    """
    try:
        from spikingjelly.clock_driven import functional
        functional.reset_net(model)
    except Exception:
        pass


@torch.no_grad()
def measure_latency_ms(model, test_loader, device, warmup=30, iters=100):
    """
    测单样本/单batch平均推理延迟（毫秒）
    建议固定 batch_size=1 或者你论文里定义的 batch_size。
    """
    model.eval()

    xs = []
    for batch in test_loader:
        x, _ = batch
        xs.append(x.to(device))
        if len(xs) >= max(warmup + iters, 8):
            break

    if len(xs) == 0:
        return float("nan")

    # warmup
    for i in range(min(warmup, len(xs))):
        reset_spiking_state(model)
        _ = model(xs[i])

    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    valid_iters = min(iters, len(xs))
    for i in range(valid_iters):
        reset_spiking_state(model)
        _ = model(xs[i])
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    return (t1 - t0) * 1000.0 / max(valid_iters, 1)


def attach_fr_hooks(model):
    """
    给所有 MultiStepLIFNode 挂 hook，统计平均放电率。
    """
    hooks = []
    buffers = []

    try:
        from spikingjelly.clock_driven.neuron import MultiStepLIFNode
    except Exception:
        return hooks, buffers

    def _hook_fn(module, inp, out):
        # out shape 通常是 [T, B, ...]
        if torch.is_tensor(out):
            fr = out.detach().float().mean().item()
            buffers.append(fr)

    for m in model.modules():
        if isinstance(m, MultiStepLIFNode):
            hooks.append(m.register_forward_hook(_hook_fn))

    return hooks, buffers


@torch.no_grad()
def measure_fr_percent(model, test_loader, device, max_batches=20):
    """
    FR% = 所有 LIF 输出脉冲张量平均值 * 100
    """
    model.eval()
    hooks, fr_buf = attach_fr_hooks(model)

    n = 0
    for batch in test_loader:
        x, _ = batch
        x = x.to(device)
        reset_spiking_state(model)
        _ = model(x)
        n += 1
        if n >= max_batches:
            break

    for h in hooks:
        h.remove()

    if len(fr_buf) == 0:
        return float("nan")
    return 100.0 * float(np.mean(fr_buf))


def count_linear_sops(in_features, out_features, active_ratio=1.0):
    # 这里按一次 MAC ≈ 1 SOP proxy 或者按你项目定义改
    return in_features * out_features * active_ratio


def count_attention_sops(tokens, dim, num_heads, active_ratio=1.0):
    """
    粗略 proxy：
      q/k/v/proj 四个线性
      attention qk^T + av
    """
    qkv_proj = 3 * tokens * dim * dim * active_ratio
    attn_core = 2 * num_heads * tokens * tokens * (dim // num_heads) * active_ratio
    out_proj = tokens * dim * dim * active_ratio
    return qkv_proj + attn_core + out_proj


def estimate_model_sops_proxy(model, input_shape=(1, 310, 16)):
    """
    如果你项目已有精确 SOP 统计器，请直接替换这里。
    当前先给一个和表格风格一致的 proxy 接口。
    """
    # 优先使用模型内部已有接口
    if hasattr(model, "calc_sops_proxy"):
        return float(model.calc_sops_proxy(input_shape=input_shape))

    # 否则尝试从结构参数估计
    # 假设：window_size=16, kernel=4, stride=2 -> N=8
    B, C_in, L = input_shape
    N = (L + 2 * 1 - 4) // 2 + 1

    embed_dim = getattr(model, "embed_dim", 192)
    depth = len(model.block) if hasattr(model, "block") else 3

    dense_sops = 0

    # patch embedding conv1d
    dense_sops += C_in * embed_dim * 4 * N

    # blocks
    for blk in model.block:
        keep_rate = getattr(blk, "keep_rate", 1.0)
        k = max(1, int(round(N * keep_rate)))
        active_ratio = k / float(N)

        num_heads = getattr(blk.attn, "num_heads", 6)
        mlp_hidden = int(embed_dim * 4)

        # attention
        dense_sops += count_attention_sops(k, embed_dim, num_heads, active_ratio=1.0)

        # mlp
        dense_sops += k * embed_dim * mlp_hidden
        dense_sops += k * mlp_hidden * embed_dim

    # cls head
    num_classes = model.head.out_features if hasattr(model.head, "out_features") else 3
    dense_sops += embed_dim * num_classes

    return float(dense_sops)


@dataclass
class ExpConfig:
    task: str
    model_name: str
    selection_strategy: str
    keep_rate: float


def format_mean_std(vals: List[float], digits=2):
    if len(vals) == 1:
        return f"{vals[0]:.{digits}f} ± 0.00"
    return f"{mean(vals):.{digits}f} ± {stdev(vals):.{digits}f}"


def run_one_setting(
    cfg: ExpConfig,
    device: torch.device,
    folds: List[int],
    seeds: List[int],
    batch_size: int,
    epochs: int,
    lr: float,
    weight_decay: float,
):
    acc_list = []
    fr_list = []
    latency_list = []
    sops_list = []

    for seed in seeds:
        set_global_seed(seed)

        for fold in folds:
            print(f"\n[Running] seed={seed}, fold={fold}, strategy={cfg.selection_strategy}, keep_rate={cfg.keep_rate}")

            train_loader, val_loader, test_loader = build_dataloaders_for_fold(fold=fold, batch_size=batch_size)

            model = build_model(
                keep_rate=cfg.keep_rate,
                selection_strategy=cfg.selection_strategy,
                device=device
            )

            model = train_one_fold(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                device=device,
                epochs=epochs,
                lr=lr,
                weight_decay=weight_decay
            )

            acc = evaluate_accuracy(model, test_loader, device)
            fr = measure_fr_percent(model, test_loader, device)
            latency = measure_latency_ms(model, test_loader, device)
            sops = estimate_model_sops_proxy(model, input_shape=(1, 310, 16))

            acc_list.append(acc)
            fr_list.append(fr)
            latency_list.append(latency)
            sops_list.append(sops)

            print(f"  acc={acc:.2f}, fr={fr:.3f}, latency={latency:.3f} ms, sops={sops/1e6:.3f} M")

    result = {
        "Task": cfg.task,
        "Model": cfg.model_name,
        "Selection Strategy": cfg.selection_strategy,
        "keep_rate": cfg.keep_rate,
        "Acc_raw": acc_list,
        "FR_raw": fr_list,
        "Latency_raw": latency_list,
        "SOPs_raw": sops_list,
        "Acc (mean±STD) ↑": format_mean_std(acc_list, digits=2),
        "FR% (mean±STD) ↓": format_mean_std(fr_list, digits=3),
        "Latency (ms) (mean±STD) ↓": format_mean_std(latency_list, digits=3),
        "Ops Proxy (per inf.)": f"SOPs: {mean(sops_list)/1e6:.3f}M",
    }
    return result


def add_reduction_vs_dense(results: List[Dict[str, Any]]):
    dense_base = None
    for r in results:
        if r["Model"] == "SNN Dense" and abs(r["keep_rate"] - 1.0) < 1e-9 and r["Selection Strategy"] == "Meanpool only":
            dense_base = mean(r["SOPs_raw"])
            break

    for r in results:
        if dense_base is None:
            r["SOP Reduction vs SNN Dense"] = "N/A"
        else:
            cur = mean(r["SOPs_raw"])
            red = (dense_base - cur) / dense_base * 100.0
            sign = "−" if red >= 0 else "+"
            r["SOP Reduction vs SNN Dense"] = f"{sign}{abs(red):.2f}%"
    return results


def save_csv(results: List[Dict[str, Any]], out_csv: str):
    fields = [
        "Task", "Model", "Selection Strategy", "keep_rate",
        "Acc (mean±STD) ↑", "Ops Proxy (per inf.)",
        "FR% (mean±STD) ↓", "Latency (ms) (mean±STD) ↓",
        "SOP Reduction vs SNN Dense"
    ]
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, "") for k in fields})


def save_markdown(results: List[Dict[str, Any]], out_md: str):
    headers = [
        "Task", "Model", "Selection Strategy", "keep_rate",
        "Acc (mean±STD) ↑", "Ops Proxy (per inf.)",
        "FR% (mean±STD) ↓", "Latency (ms) (mean±STD) ↓",
        "SOP Reduction vs SNN Dense"
    ]
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("|" + "|".join([" --- " for _ in headers]) + "|\n")
        for r in results:
            row = [str(r.get(h, "")) for h in headers]
            f.write("| " + " | ".join(row) + " |\n")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 你可以按真实实验改
    folds = [0, 1, 2, 3, 4]
    seeds = [42]   # 如果你想更稳，可以改成 [1,2,3]
    batch_size = 32
    epochs = 100
    lr = 1e-3
    weight_decay = 1e-4

    exps = [
        ExpConfig("SEED", "SNN Dense", "Meanpool only", 1.00),
        ExpConfig("SEED", "SNN Dense", "Window TopK", 1.00),
        ExpConfig("SEED", "SNN Dense", "Strong Window TopK", 1.00),
        ExpConfig("SEED", "SNN + STR-Pruner", "Meanpool only", 0.75),
        ExpConfig("SEED", "SNN + STR-Pruner", "Window TopK", 0.75),
        ExpConfig("SEED", "SNN + STR-Pruner", "Strong Window TopK", 0.75),
    ]

    results = []
    for cfg in exps:
        result = run_one_setting(
            cfg=cfg,
            device=device,
            folds=folds,
            seeds=seeds,
            batch_size=batch_size,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
        )
        results.append(result)

    results = add_reduction_vs_dense(results)

    os.makedirs("results_seed_schemeB", exist_ok=True)
    save_csv(results, "results_seed_schemeB/seed_schemeB_table.csv")
    save_markdown(results, "results_seed_schemeB/seed_schemeB_table.md")

    with open("results_seed_schemeB/seed_schemeB_raw.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\nDone. Results saved to results_seed_schemeB/")


if __name__ == "__main__":
    main()