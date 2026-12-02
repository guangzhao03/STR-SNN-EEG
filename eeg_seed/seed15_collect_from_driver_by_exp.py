import re
import argparse
import numpy as np


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=str, required=True)
    return ap.parse_args()


def main():
    args = parse_args()

    with open(args.log, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    # 按实验块切开
    exp_pattern = r"SAVE -> (.+?)\n"
    exp_matches = list(re.finditer(exp_pattern, text))

    if not exp_matches:
        print("No experiment blocks found.")
        return

    for i, m in enumerate(exp_matches):
        exp_dir = m.group(1).strip()
        start = m.end()
        end = exp_matches[i + 1].start() if i + 1 < len(exp_matches) else len(text)
        block = text[start:end]

        # 每个 subject 一个块
        subj_blocks = re.split(r">>> subject\s+\d+\s*", block)
        accs, f1s = [], []

        for sb in subj_blocks[1:]:
            acc_m = re.findall(r"Mean Acc:\s*([0-9.]+)%\s*\|\s*Std:\s*([0-9.]+)%", sb)
            f1_m = re.findall(r"Mean Macro-F1:\s*([0-9.]+)%\s*\|\s*Std:\s*([0-9.]+)%", sb)

            if acc_m and f1_m:
                accs.append(float(acc_m[-1][0]))
                f1s.append(float(f1_m[-1][0]))

        print("--------------------------------------------------------------")
        print(exp_dir)
        print("--------------------------------------------------------------")

        if len(accs) == 0:
            print("No valid subject summaries found.\n")
            continue

        accs = np.array(accs, dtype=np.float64)
        f1s = np.array(f1s, dtype=np.float64)

        print(f"15-subject Mean Acc = {accs.mean():.2f}% | Std = {accs.std(ddof=1):.2f}% (n={len(accs)})")
        print(f"15-subject Mean Macro-F1 = {f1s.mean():.2f}% | Std = {f1s.std(ddof=1):.2f}% (n={len(f1s)})")
        print()


if __name__ == "__main__":
    main()