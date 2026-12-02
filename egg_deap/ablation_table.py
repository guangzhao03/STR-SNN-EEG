import os, re, glob, argparse
import numpy as np


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", type=str, default="./kprate")
    ap.add_argument("--out_csv", type=str, default="./kprate/ablation_table.csv")

    # 你的设置：valence=1.0 / arousal=0.25
    ap.add_argument("--valence_train_topk", type=str, default="1.0")
    ap.add_argument("--arousal_train_topk", type=str, default="0.25")

    # 消融表里 pruner 用哪个 keep_rate（建议 0.5）
    ap.add_argument("--pruner_keep_rate", type=float, default=0.5)

    # 目录模式名（与你的目录一致）
    ap.add_argument("--eval_mode", type=str, default="eval0.25")
    ap.add_argument("--meanpool_mode", type=str, default="meanpool")
    return ap.parse_args()


def kr_tag(kr: float) -> str:
    """
    统一 tag：
      1.0  -> 1p0
      0.75 -> 0p75
      0.5  -> 0p5
      0.25 -> 0p25
    """
    s = f"{kr:.2f}"      # 1.00 / 0.50 / 0.25 / 0.75
    s = s.rstrip("0")    # 1. / 0.5 / 0.25 / 0.75
    if s.endswith("."):
        s += "0"         # 1. -> 1.0
    return s.replace(".", "p")


def exp_dir(base_dir: str, label: str, train_topk: str, mode: str, keep_rate: float) -> str:
    tag = kr_tag(keep_rate)
    return os.path.join(base_dir, f"{label}_train{train_topk}_{mode}_kr{tag}")


def collect_all_logs(base_dir: str, exp_name: str):
    """
    ✅ 关键：你的 log 在 ./kprate/logs/<exp_name>/subXX/*.log
    所以这里直接抓：
      base_dir/logs/exp_name/**/*.log
    同时也兼容你把 log 放回 exp_dir 根目录的情况。
    """
    cand = []

    # 1) 优先：你现在的结构
    cand += glob.glob(os.path.join(base_dir, "logs", exp_name, "**", "*.log"), recursive=True)

    # 2) 兼容：log 直接在 exp_dir 里
    cand += glob.glob(os.path.join(base_dir, exp_name, "*.log"))

    # 3) 兼容：exp_dir 下任意层
    cand += glob.glob(os.path.join(base_dir, exp_name, "**", "*.log"), recursive=True)

    return sorted(set(cand))


def infer_subject_id_from_path(path: str):
    """
    从路径里推断 subXX：
      .../sub15/xxx.log
      .../sub15_xxx.log
    """
    # 1) 先从父目录找 subXX
    parent = os.path.basename(os.path.dirname(path))
    m = re.match(r"sub(\d{2})$", parent)
    if m:
        return f"sub{m.group(1)}"

    # 2) 再从文件名找 subXX
    base = os.path.basename(path)
    m = re.search(r"(sub\d{2})", base)
    if m:
        return m.group(1)

    return None


def read_subject_accs(base_dir: str, exp_dir_path: str, label: str):
    exp_name = os.path.basename(exp_dir_path)
    logs = collect_all_logs(base_dir, exp_name)

    if not logs:
        raise FileNotFoundError(
            f"No .log files found for exp:\n"
            f"  {exp_dir_path}\n"
            f"Expected under:\n"
            f"  {os.path.join(base_dir, 'logs', exp_name, 'subXX', '*.log')}"
        )

    subj2acc = {}

    for fn in logs:
        # 只处理匹配 label 的日志（防止一个目录混入 valence/arousal）
        # 如果你的 log 文件名不含 label，也没关系：我们仍然读内容来判断
        with open(fn, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()

        # 内容里必须出现 Mean Best Trial Acc
        ms = re.findall(r"Mean Best Trial Acc:\s*([0-9.]+)%", txt)
        if not ms:
            continue

        # 内容里尽量包含 label（可选过滤：更安全）
        # 如果你确定不会混日志，可以注释掉这段
        if label not in txt and label not in os.path.basename(fn):
            # 有些日志不写 label，这里不强制过滤（否则会漏）
            pass

        sub = infer_subject_id_from_path(fn)
        if sub is None:
            # 没有 subXX 就跳过
            continue

        subj2acc[sub] = float(ms[-1])

    if len(subj2acc) == 0:
        raise ValueError(
            f"Found .log files but none contains parsable 'Mean Best Trial Acc' for label={label}\n"
            f"Exp: {exp_dir_path}\n"
            f"Example logs scanned:\n  " + "\n  ".join(logs[:5])
        )

    vals = np.array([subj2acc[k] for k in sorted(subj2acc.keys())], dtype=np.float64)
    mean = float(vals.mean())
    std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    sem = float(std / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
    return mean, std, sem, int(len(vals))


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    pr_kr = float(args.pruner_keep_rate)
    base_kr = 1.0

    configs = [
        ("SNN + meanpool (baseline)", args.meanpool_mode, base_kr),
        (f"SNN + TopK pooling ({args.eval_mode})", args.eval_mode, base_kr),
        ("SNN + STR-Pruner (meanpool)", args.meanpool_mode, pr_kr),
        (f"SNN + STR-Pruner + TopK ({args.eval_mode})", args.eval_mode, pr_kr),
    ]

    rows = []
    for label, train_topk in [("valence", args.valence_train_topk), ("arousal", args.arousal_train_topk)]:
        for setting, mode, kr in configs:
            d = exp_dir(args.base_dir, label, train_topk, mode, kr)
            mean, std, sem, n = read_subject_accs(args.base_dir, d, label)
            rows.append((label, train_topk, setting, mode, kr, mean, std, sem, n))

    for r in rows:
        label, train_topk, setting, mode, kr, mean, std, sem, n = r
        print(f"{label:7s} | train_topk={train_topk:>4s} | {setting:32s} | mode={mode:9s} | kr={kr:<4} | "
              f"mean={mean:.2f} std={std:.2f} sem={sem:.2f} n={n}")

    with open(args.out_csv, "w", encoding="utf-8") as f:
        f.write("label,train_topk,setting,mode,keep_rate,mean,std,sem,n\n")
        for r in rows:
            label, train_topk, setting, mode, kr, mean, std, sem, n = r
            f.write(f"{label},{train_topk},{setting},{mode},{kr},{mean:.6f},{std:.6f},{sem:.6f},{n}\n")

    print("Saved:", args.out_csv)


if __name__ == "__main__":
    main()