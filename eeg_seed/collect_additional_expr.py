"""Copy final Exp1/Exp2/Exp3 summary CSVs to a local output directory."""

from __future__ import annotations

import argparse
import os
import shutil
from datetime import datetime


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_results", type=str, default="./results")
    ap.add_argument("--out_dir", type=str, default="./additional_expr")
    return ap.parse_args()


FILES = {
    "exp1_token_score_ablation.csv": "exp1_token_score_ablation.csv",
    "exp2_topk_calibration.csv": "exp2_topk_calibration.csv",
    "exp3_seed_leave_one_session_out.csv": "exp3_seed_leave_one_session_out.csv",
}


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    copied = []
    missing = []
    for src_name, dst_name in FILES.items():
        src = os.path.join(args.src_results, src_name)
        dst = os.path.join(args.out_dir, dst_name)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            copied.append(dst_name)
            print(f"Copied {src} -> {dst}")
        else:
            missing.append(src_name)
            print(f"[MISSING] {src}")

    manifest = os.path.join(args.out_dir, "README.txt")
    with open(manifest, "w", encoding="utf-8") as f:
        f.write("SEED additional experiments summary\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n\n")
        f.write("Files:\n")
        f.write("  exp1_token_score_ablation.csv  - EEG-aware token score ablation (M1/M2/M4/M5 + SOPs/Energy/Latency)\n")
        f.write("  exp2_topk_calibration.csv      - Calibrated TopK W1/W2/W3 from M4 logits\n")
        f.write("  exp3_seed_leave_one_session_out.csv - LOSO L1/L2/L3 (L3=eeg_cb_temp+calibrated_entropy)\n\n")
        f.write(f"Output directory: {os.path.abspath(args.out_dir)}\n\n")
        f.write(f"Copied: {', '.join(copied) or 'none'}\n")
        f.write(f"Missing: {', '.join(missing) or 'none'}\n")

    print(f"Manifest: {manifest}")
    if len(copied) == 3:
        print("All three experiment summaries collected in additional_expr/")
    elif missing:
        print(f"Waiting for: {missing}")


if __name__ == "__main__":
    main()
