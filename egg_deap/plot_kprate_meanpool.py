import os, re, glob
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = "./kprate"

def parse_summary(label, train_topk, kr_list=(0.25, 0.5, 0.75, 1.0)):
    """
    Returns:
      x: keep_rate array
      mean: across-subject mean
      std: across-subject std (ddof=1)
      sem: std/sqrt(n)
      n: number of subjects found
    """
    means, stds, sems, ns = [], [], [], []

    for kr in kr_list:
        kr_tag = str(kr).replace(".", "p")  # 0.25 -> 0p25
        exp_dir = os.path.join(BASE_DIR, f"{label}_train{train_topk}_meanpool_kr{kr_tag}")
        logs = sorted(glob.glob(os.path.join(exp_dir, f"sub??_{label}_meanpool.log")))
        if len(logs) == 0:
            raise FileNotFoundError(f"No logs found in {exp_dir}")

        vals = []
        for fn in logs:
            with open(fn, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
            m = re.findall(r"Mean Best Trial Acc:\s*([0-9.]+)%", txt)
            if not m:
                raise ValueError(f"Cannot find Mean Best Trial Acc in {fn}")
            vals.append(float(m[-1]))

        vals = np.array(vals, dtype=np.float32)
        n = len(vals)
        mean = vals.mean()
        std = vals.std(ddof=1) if n > 1 else 0.0
        sem = std / np.sqrt(n) if n > 0 else 0.0

        means.append(mean); stds.append(std); sems.append(sem); ns.append(n)

    return (np.array(kr_list, dtype=np.float32),
            np.array(means, dtype=np.float32),
            np.array(stds, dtype=np.float32),
            np.array(sems, dtype=np.float32),
            np.array(ns, dtype=np.int32))

def plot_curve(x, mean, err, label, train_topk, out_prefix, err_name="SEM"):
    """
    Plot mean ± err vs keep_rate with fixed xticks and baseline at keep_rate=1.0.
    Saves PDF+SVG+PNG.
    """
    # baseline at keep_rate=1.0 (last point)
    baseline = float(mean[-1])

    plt.figure(figsize=(6.2, 4.2))
    plt.errorbar(x, mean, yerr=err, marker='o', capsize=4, linewidth=1.5)

    # fixed xticks
    plt.xticks(x, [f"{v:.2f}".rstrip("0").rstrip(".") for v in x])

    # baseline line
    plt.axhline(baseline, linestyle="--", linewidth=1.2)
    plt.text(x[0], baseline, " baseline (keep_rate=1.0)", va="bottom")

    plt.xlabel("keep_rate")
    plt.ylabel("Across-subject Mean Best Trial Acc (%)")
    plt.title(f"{label.capitalize()} (train_topk={train_topk}, eval=meanpool, err={err_name})")
    plt.grid(True, alpha=0.3)

    pdf_path = os.path.join(BASE_DIR, f"{out_prefix}.pdf")
    svg_path = os.path.join(BASE_DIR, f"{out_prefix}.svg")
    png_path = os.path.join(BASE_DIR, f"{out_prefix}.png")

    plt.tight_layout()
    plt.savefig(pdf_path)          # 矢量
    plt.savefig(svg_path)          # 矢量
    plt.savefig(png_path, dpi=200) # 方便快速查看
    plt.close()

    return pdf_path, svg_path, png_path

def main(error_mode="sem"):
    # 你当前设置：valence train_topk=1.0；arousal train_topk=0.25
    x_v, m_v, s_v, se_v, n_v = parse_summary("valence", "1.0")
    x_a, m_a, s_a, se_a, n_a = parse_summary("arousal", "0.25")

    if error_mode.lower() == "std":
        err_v, err_a = s_v, s_a
        err_name = "STD"
    else:
        err_v, err_a = se_v, se_a
        err_name = "SEM"

    # 1) Valence
    pv = plot_curve(
        x_v, m_v, err_v,
        label="valence", train_topk="1.0",
        out_prefix=f"valence_meanpool_keep_rate_curve_{err_name.lower()}",
        err_name=err_name
    )

    # 2) Arousal
    pa = plot_curve(
        x_a, m_a, err_a,
        label="arousal", train_topk="0.25",
        out_prefix=f"arousal_meanpool_keep_rate_curve_{err_name.lower()}",
        err_name=err_name
    )

    # 3) 保存表格（同时写 std 和 sem）
    out_txt = os.path.join(BASE_DIR, "meanpool_keep_rate_table.txt")
    with open(out_txt, "w") as f:
        f.write("Valence (train_topk=1.0, eval=meanpool)\n")
        for kr, mean, std, sem, n in zip(x_v, m_v, s_v, se_v, n_v):
            f.write(f"  keep_rate={kr:<4}  mean={mean:.2f}%  std={std:.2f}%  sem={sem:.2f}%  n={n}\n")

        f.write("\nArousal (train_topk=0.25, eval=meanpool)\n")
        for kr, mean, std, sem, n in zip(x_a, m_a, s_a, se_a, n_a):
            f.write(f"  keep_rate={kr:<4}  mean={mean:.2f}%  std={std:.2f}%  sem={sem:.2f}%  n={n}\n")

    print("Saved curves:")
    print(" - Valence:", pv)
    print(" - Arousal:", pa)
    print("Saved table:")
    print(" -", out_txt)

if __name__ == "__main__":
    # 默认用 SEM（更适合主文展示趋势）
    # 想看 STD：main("std")
    main("sem")