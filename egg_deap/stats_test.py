import os
import glob
import json
import math
import argparse
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import ttest_rel, wilcoxon


def cohens_d_paired(x: np.ndarray, y: np.ndarray) -> float:
    """
    Cohen's d for paired samples:
        d = mean(diff) / std(diff, ddof=1)
    """
    diff = x - y
    sd = diff.std(ddof=1)
    if np.isclose(sd, 0.0):
        return 0.0
    return float(diff.mean() / sd)


def load_subject_scores(
    save_dir: str,
    label_type: str,
    keep_rate: float,
    train_topk_ratio: float,
    eval_topk_ratio: float,
    selection_name: str,
    metric_key: str,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    从 summary JSON 中读取每个 subject 的结果。
    返回:
        subject_ids: np.ndarray shape [N]
        scores: np.ndarray shape [N]
        files: 对应文件路径列表
    """
    pattern = os.path.join(
        save_dir,
        (
            f"summary_sub*_"
            f"{label_type}_"
            f"kr{keep_rate:.2f}_"
            f"trainTop{train_topk_ratio:.2f}_"
            f"evalTop{eval_topk_ratio:.2f}_"
            f"{selection_name}.json"
        )
    )
    files = sorted(glob.glob(pattern))

    if len(files) == 0:
        raise FileNotFoundError(f"未找到任何文件，pattern = {pattern}")

    subject_ids = []
    scores = []

    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            obj = json.load(f)

        if metric_key not in obj:
            raise KeyError(f"{fp} 中不存在 metric_key = {metric_key}")

        subject_ids.append(int(obj["subject_id"]))
        scores.append(float(obj[metric_key]))

    subject_ids = np.asarray(subject_ids, dtype=int)
    scores = np.asarray(scores, dtype=float)

    order = np.argsort(subject_ids)
    return subject_ids[order], scores[order], [files[i] for i in order]


def align_subjects(
    sub_a: np.ndarray,
    score_a: np.ndarray,
    sub_b: np.ndarray,
    score_b: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    只保留两个配置共同拥有的 subjects，并按 subject_id 对齐。
    """
    common = np.intersect1d(sub_a, sub_b)
    if len(common) == 0:
        raise ValueError("两组结果没有共同 subject，无法做配对检验。")

    idx_a = np.nonzero(np.isin(sub_a, common))[0]
    idx_b = np.nonzero(np.isin(sub_b, common))[0]

    sub_a2 = sub_a[idx_a]
    sub_b2 = sub_b[idx_b]
    score_a2 = score_a[idx_a]
    score_b2 = score_b[idx_b]

    order_a = np.argsort(sub_a2)
    order_b = np.argsort(sub_b2)

    sub_a2 = sub_a2[order_a]
    sub_b2 = sub_b2[order_b]
    score_a2 = score_a2[order_a]
    score_b2 = score_b2[order_b]

    if not np.array_equal(sub_a2, sub_b2):
        raise ValueError("共同 subjects 对齐失败。")

    return sub_a2, score_a2, score_b2


def paired_test_report(
    name: str,
    better: np.ndarray,
    baseline: np.ndarray,
    subject_ids: np.ndarray,
    alpha: float = 0.05,
) -> Dict:
    """
    对两组配对结果做统计检验并打印报告。
    better - baseline 的方向用于解释 mean_diff。
    """
    n = len(subject_ids)
    diff = better - baseline

    t_res = ttest_rel(better, baseline, nan_policy="raise")
    try:
        w_res = wilcoxon(better, baseline, zero_method="wilcox", correction=False, alternative="two-sided")
        w_stat = float(w_res.statistic)
        w_p = float(w_res.pvalue)
    except ValueError:
        # 全相等时 wilcoxon 可能报错
        w_stat = float("nan")
        w_p = float("nan")

    mean_better = float(np.mean(better))
    std_better = float(np.std(better, ddof=1)) if n > 1 else 0.0
    mean_base = float(np.mean(baseline))
    std_base = float(np.std(baseline, ddof=1)) if n > 1 else 0.0

    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    sem_diff = float(std_diff / math.sqrt(n)) if n > 0 else float("nan")
    effect_d = cohens_d_paired(better, baseline)

    print("=" * 88)
    print(f"[{name}]")
    print(f"n subjects                 : {n}")
    print(f"subjects used              : {subject_ids.tolist()}")
    print(f"config A mean ± std        : {mean_better:.4f} ± {std_better:.4f}")
    print(f"config B mean ± std        : {mean_base:.4f} ± {std_base:.4f}")
    print(f"mean diff (A - B)          : {mean_diff:.4f}")
    print(f"std diff                   : {std_diff:.4f}")
    print(f"sem diff                   : {sem_diff:.4f}")
    print(f"paired t-test              : t = {float(t_res.statistic):.6f}, p = {float(t_res.pvalue):.6g}")
    print(f"Wilcoxon signed-rank       : W = {w_stat:.6f}, p = {w_p:.6g}")
    print(f"Cohen's d (paired)         : {effect_d:.6f}")

    if np.isfinite(float(t_res.pvalue)):
        print(
            f"t-test significance        : {'YES' if float(t_res.pvalue) < alpha else 'NO'} "
            f"(alpha={alpha})"
        )
    if np.isfinite(w_p):
        print(
            f"Wilcoxon significance      : {'YES' if w_p < alpha else 'NO'} "
            f"(alpha={alpha})"
        )

    return {
        "name": name,
        "n": n,
        "subjects": subject_ids.tolist(),
        "mean_A": mean_better,
        "std_A": std_better,
        "mean_B": mean_base,
        "std_B": std_base,
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "sem_diff": sem_diff,
        "t_stat": float(t_res.statistic),
        "t_p": float(t_res.pvalue),
        "w_stat": w_stat,
        "w_p": w_p,
        "cohens_d_paired": effect_d,
    }


def run_one_comparison(
    name: str,
    save_dir: str,
    cfg_A: Dict,
    cfg_B: Dict,
    metric_key: str,
    alpha: float,
) -> Dict:
    """
    cfg_A / cfg_B 结构示例:
    {
        "label_type": "valence",
        "keep_rate": 0.5,
        "train_topk_ratio": 1.0,
        "eval_topk_ratio": 1.0,
        "selection_name": "micro_mean_pruned",
    }
    """
    sub_A, score_A, files_A = load_subject_scores(
        save_dir=save_dir,
        metric_key=metric_key,
        **cfg_A,
    )
    sub_B, score_B, files_B = load_subject_scores(
        save_dir=save_dir,
        metric_key=metric_key,
        **cfg_B,
    )

    subject_ids, score_A_aligned, score_B_aligned = align_subjects(
        sub_A, score_A, sub_B, score_B
    )

    print("\n" + "#" * 88)
    print(f"Comparison: {name}")
    print(f"Metric    : {metric_key}")
    print("Config A  :", cfg_A)
    print("Config B  :", cfg_B)
    print(f"Found A   : {len(files_A)} files")
    print(f"Found B   : {len(files_B)} files")

    result = paired_test_report(
        name=name,
        better=score_A_aligned,
        baseline=score_B_aligned,
        subject_ids=subject_ids,
        alpha=alpha,
    )
    result["config_A"] = cfg_A
    result["config_B"] = cfg_B
    result["metric_key"] = metric_key
    return result


def main():
    parser = argparse.ArgumentParser(
        description="自动运行三组配对显著性检验（读取 train.py 输出的 subject summary JSON）"
    )
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument(
        "--metric_key",
        type=str,
        default="subject_cv_mean_acc_meanpool",
        choices=["subject_cv_mean_acc_meanpool", "subject_cv_mean_acc_topk"],
        help="做统计检验时用哪个 subject-level 指标",
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--export_json", type=str, default="",
                        help="可选：将统计结果保存到 JSON 文件")
    args = parser.parse_args()

    all_results = []

    # 1) Valence: sweet spot (0.5) vs dense (1.0)
    result_1 = run_one_comparison(
        name="Valence: keep_rate=0.50 vs keep_rate=1.00 (meanpool main result)",
        save_dir=args.save_dir,
        metric_key=args.metric_key,
        alpha=args.alpha,
        cfg_A={
            "label_type": "valence",
            "keep_rate": 0.50,
            "train_topk_ratio": 1.00,
            "eval_topk_ratio": 1.00,
            "selection_name": "micro_mean_pruned",
        },
        cfg_B={
            "label_type": "valence",
            "keep_rate": 1.00,
            "train_topk_ratio": 1.00,
            "eval_topk_ratio": 1.00,
            "selection_name": "micro_mean_dense",
        },
    )
    all_results.append(result_1)

    # 2) Arousal: sweet spot (0.25) vs dense (1.0)
    result_2 = run_one_comparison(
        name="Arousal: keep_rate=0.25 vs keep_rate=1.00 (no significant drop check)",
        save_dir=args.save_dir,
        metric_key=args.metric_key,
        alpha=args.alpha,
        cfg_A={
            "label_type": "arousal",
            "keep_rate": 0.25,
            "train_topk_ratio": 0.25,
            "eval_topk_ratio": 1.00,
            "selection_name": "micro_mean_pruned",
        },
        cfg_B={
            "label_type": "arousal",
            "keep_rate": 1.00,
            "train_topk_ratio": 0.25,
            "eval_topk_ratio": 1.00,
            "selection_name": "micro_mean_dense",
        },
    )
    all_results.append(result_2)

    # 3) Dual vs Micro (deployment mode vs accuracy-oriented micro)
    # 这里默认比较 Valence 的 sweet spot 配置；如果你想换成 Arousal，可再补一组。
    result_3 = run_one_comparison(
        name="Valence: Dual vs Micro+Mean",
        save_dir=args.save_dir,
        metric_key=args.metric_key,
        alpha=args.alpha,
        cfg_A={
            "label_type": "valence",
            "keep_rate": 0.50,
            "train_topk_ratio": 1.00,
            "eval_topk_ratio": 0.25,
            "selection_name": "dual",
        },
        cfg_B={
            "label_type": "valence",
            "keep_rate": 0.50,
            "train_topk_ratio": 1.00,
            "eval_topk_ratio": 1.00,
            "selection_name": "micro_mean",
        },
    )
    all_results.append(result_3)

    print("\n" + "=" * 88)
    print("Summary (compact)")
    for r in all_results:
        sig_t = "YES" if r["t_p"] < args.alpha else "NO"
        sig_w = "YES" if np.isfinite(r["w_p"]) and r["w_p"] < args.alpha else "NO"
        print(
            f"- {r['name']}\n"
            f"  mean_diff={r['mean_diff']:.4f}, "
            f"t_p={r['t_p']:.6g}, wilcoxon_p={r['w_p']:.6g}, "
            f"sig_t={sig_t}, sig_w={sig_w}, d={r['cohens_d_paired']:.4f}"
        )

    if args.export_json:
        out = {
            "save_dir": args.save_dir,
            "metric_key": args.metric_key,
            "alpha": args.alpha,
            "results": all_results,
        }
        with open(args.export_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"\n已保存统计结果到: {args.export_json}")


if __name__ == "__main__":
    main()