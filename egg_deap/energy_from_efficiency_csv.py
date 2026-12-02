import csv
import argparse


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", type=str, required=True)
    ap.add_argument("--out_csv", type=str, required=True)
    ap.add_argument("--sops_unit", type=str, default="K", choices=["K", "M"])
    ap.add_argument("--e_ac_pj", type=float, default=0.9, help="pJ per AC")
    ap.add_argument("--flops_m", type=float, default=0.0, help="optional MAC term in millions")
    ap.add_argument("--e_mac_pj", type=float, default=4.6, help="pJ per MAC")
    return ap.parse_args()


def main():
    args = parse_args()

    with open(args.in_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    out_rows = []
    for r in rows:
        if "sops_mean_k" in r:
            sops = float(r["sops_mean_k"])
            sops_count = sops * 1e3
        elif "sops_mean_m" in r:
            sops = float(r["sops_mean_m"])
            sops_count = sops * 1e6
        else:
            raise KeyError("Cannot find sops_mean_k or sops_mean_m in CSV")

        energy_pj_ac = sops_count * args.e_ac_pj
        energy_pj_mac = args.flops_m * 1e6 * args.e_mac_pj
        energy_uj_total = (energy_pj_ac + energy_pj_mac) / 1e6
        energy_uj_ac_only = energy_pj_ac / 1e6

        r["energy_uJ_ac_only"] = f"{energy_uj_ac_only:.6f}"
        r["energy_uJ_total"] = f"{energy_uj_total:.6f}"
        r["E_AC_pJ"] = f"{args.e_ac_pj:.3f}"
        r["E_MAC_pJ"] = f"{args.e_mac_pj:.3f}"
        r["FLOPs_M_used"] = f"{args.flops_m:.6f}"
        out_rows.append(r)

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    print("Saved:", args.out_csv)
    print("Note: energy_uJ_ac_only = SOPs * E_AC ; energy_uJ_total = SOPs * E_AC + FLOPs * E_MAC")


if __name__ == "__main__":
    main()