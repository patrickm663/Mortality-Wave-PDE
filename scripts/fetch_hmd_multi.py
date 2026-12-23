#!/usr/bin/env python3
"""Download and audit all 21 complete HMD country tables (1950-2016, ages 0-99)."""

import csv
import io
import time
import urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = (
    "https://raw.githubusercontent.com/patrickm663/"
    "bayesian-neural-networks-for-actuarial-mortality-modelling/main/data"
)

COUNTRIES = [
    "AUS", "AUT", "BEL", "BGR", "CAN", "CHE", "CZE",
    "DNK", "ESP", "FIN", "FRATNP", "GBR_NP", "HUN", "IRL",
    "ITA", "JPN", "NLD", "NOR", "NZL_NP", "SWE", "USA",
]

YEARS = list(range(1950, 2017))  # 67 years: 1950..2016
AGES = list(range(0, 100))       # 100 ages: 0..99
FLOOR = 1e-6


def main() -> None:
    clean_rows = []
    summary_rows = []
    total_raw_zero_f = 0
    total_raw_zero_m = 0

    for code in COUNTRIES:
        url = f"{BASE_URL}/{code}_Mx_1x1.csv"
        req = urllib.request.Request(url, headers={"User-Agent": "MortalityWavePDE/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            txt = resp.read().decode("utf-8")
        time.sleep(0.15)

        grid: dict[tuple[int, int], tuple[float, float]] = {}
        for r in csv.DictReader(io.StringIO(txt)):
            yr = int(r["Year"])
            ag_s = r["Age"].replace("+", "").strip()
            if not ag_s.isdigit():
                continue
            a = int(ag_s)
            if 1950 <= yr <= 2016 and 0 <= a <= 99:
                fs = r["Female"].strip()
                ms = r["Male"].strip()
                mf = 0.0 if fs in ("", "NA", "missing", ".") else float(fs)
                mm = 0.0 if ms in ("", "NA", "missing", ".") else float(ms)
                grid[(yr, a)] = (mf, mm)

        assert len(grid) == 6700, f"{code}: expected 6700 rows, got {len(grid)}"

        zf_tr = zf_te = zm_tr = zm_te = 0
        e0_proxy_check = []
        Mf = np.zeros((100, 67))
        Mm = np.zeros((100, 67))
        for k, yr in enumerate(YEARS):
            split = "train" if yr <= 2000 else "test"
            for j, a in enumerate(AGES):
                mf_raw, mm_raw = grid[(yr, a)]
                if mf_raw <= 0.0:
                    if split == "train":
                        zf_tr += 1
                    else:
                        zf_te += 1
                if mm_raw <= 0.0:
                    if split == "train":
                        zm_tr += 1
                    else:
                        zm_te += 1
                mf_fl = max(mf_raw, FLOOR)
                mm_fl = max(mm_raw, FLOOR)
                Mf[j, k] = mf_fl
                Mm[j, k] = mm_fl
                clean_rows.append({
                    "country": code, "sex": "Female", "year": yr, "age": a,
                    "split": split, "mx_raw": f"{mf_raw:.8f}",
                    "mx_floored": f"{mf_fl:.8f}", "u_log": f"{np.log(mf_fl):.8f}",
                })
                clean_rows.append({
                    "country": code, "sex": "Male", "year": yr, "age": a,
                    "split": split, "mx_raw": f"{mm_raw:.8f}",
                    "mx_floored": f"{mm_fl:.8f}", "u_log": f"{np.log(mm_fl):.8f}",
                })

        total_raw_zero_f += zf_tr + zf_te
        total_raw_zero_m += zm_tr + zm_te
        # Adult (40..99) mean Gompertz slope and 1950->2000 effective wave speed
        for sex, M, ztr, zte in [("Female", Mf, zf_tr, zf_te), ("Male", Mm, zm_tr, zm_te)]:
            U = np.log(M[40:, :])
            dudx = float(np.mean(np.diff(U, axis=0)))
            imp_50_00 = -float(np.mean(U[:, 50] - U[:, 0])) / 50.0
            imp_00_16 = -float(np.mean(U[:, 66] - U[:, 50])) / 16.0
            inv_adult_te = int(np.sum(np.diff(M[40:, 51:], axis=0) < 0))
            summary_rows.append({
                "country": code, "sex": sex,
                "zero_train": ztr, "zero_test": zte,
                "mean_dudx_40_99": f"{dudx:.5f}",
                "imp_1950_2000_pct": f"{100.0 * imp_50_00:.4f}",
                "imp_2000_2016_pct": f"{100.0 * imp_00_16:.4f}",
                "veff_1950_2000": f"{imp_50_00 / dudx:.4f}",
                "veff_2000_2016": f"{imp_00_16 / dudx:.4f}",
                "adult_inv_test": inv_adult_te,
            })

    out_path = DATA_DIR / "hmd_21countries_0_99.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(clean_rows[0].keys()))
        w.writeheader()
        w.writerows(clean_rows)

    sum_path = DATA_DIR / "hmd_cohort_summary.csv"
    with sum_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    tot_cells = len(clean_rows)
    tot_zero = total_raw_zero_f + total_raw_zero_m
    print(f"HMD_OK: {len(COUNTRIES)} countries, {len(COUNTRIES)*2} populations, {tot_cells:,} cells")
    print(f"Raw zero/non-positive cells: {tot_zero} ({100*tot_zero/tot_cells:.3f}%) [F={total_raw_zero_f}, M={total_raw_zero_m}]")
    print(f"Saved: {out_path.name} ({out_path.stat().st_size:,} bytes)")
    print(f"Saved: {sum_path.name}")
    # Print concise extremes
    v_tr = [float(r["veff_1950_2000"]) for r in summary_rows]
    v_te = [float(r["veff_2000_2016"]) for r in summary_rows]
    inv_te = sum(r["adult_inv_test"] for r in summary_rows)
    print(f"Adult (40-99) v_eff 1950-2000 min/med/max: {min(v_tr):.3f} / {np.median(v_tr):.3f} / {max(v_tr):.3f} yr/yr")
    print(f"Adult (40-99) v_eff 2000-2016 min/med/max: {min(v_te):.3f} / {np.median(v_te):.3f} / {max(v_te):.3f} yr/yr")
    print(f"Ground-truth adult (40-99) age inversions (2001-2016): {inv_te}/{42*16*59}")


if __name__ == "__main__":
    main()
