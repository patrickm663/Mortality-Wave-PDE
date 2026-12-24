#!/usr/bin/env python3
"""Summarise canonical 21-country (42-population) HMD benchmark results."""

import csv
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"

MODELS = [
    "Naive-Last",
    "LC-Full",
    "LC-Full-JO",
    "LC-Recent",
    "LC-Recent-JO",
    "Li-Lee",
    "Li-Lee-JO",
    "BlackBox-MLP",
    "MP-EmbedNet",
    "LG-AutoRegNet",
    "Wave-PDE-Const",
    "Wave-PDE-UDE",
    "Wave-PDE-Global",
]


def boot_ci_median(vals: np.ndarray, n_boot: int = 10_000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    meds = np.median(vals[idx], axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return float(lo), float(hi)


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def agg_rows(sub: list[dict], model: str) -> dict:
    rmses = np.array([r["log_rmse"] for r in sub])
    rw = np.array([r["rw_mse_1e4"] for r in sub])
    mapes = np.array([r["rate_mape"] for r in sub])
    lbias = np.array([r["mean_log_bias"] for r in sub])
    rbias = np.array([r["agg_rate_bias_pct"] for r in sub])
    e0_mae = np.array([r["e0_mae"] for r in sub])
    e0_bias = np.array([r["e0_bias"] for r in sub])
    a65_mae = np.array([r["a65_mae_pct"] for r in sub])
    a65_bias = np.array([r["a65_bias_pct"] for r in sub])
    invs = sum(r["adult_inversions"] for r in sub)
    max_inv = len(sub) * 16 * 59
    lo, hi = boot_ci_median(rmses)
    return {
        "model": model,
        "n_pops": len(sub),
        "n_params_eff": sub[0]["n_params_eff"],
        "med_log_rmse": float(np.median(rmses)),
        "ci_lo": lo,
        "ci_hi": hi,
        "mean_log_rmse": float(np.mean(rmses)),
        "med_rw_mse_1e4": float(np.median(rw)),
        "mean_rw_mse_1e4": float(np.mean(rw)),
        "mean_rate_mape": float(np.mean(mapes)),
        "mean_log_bias": float(np.mean(lbias)),
        "mean_agg_rate_bias_pct": float(np.mean(rbias)),
        "mean_e0_mae": float(np.mean(e0_mae)),
        "mean_e0_bias": float(np.mean(e0_bias)),
        "mean_a65_mae_pct": float(np.mean(a65_mae)),
        "mean_a65_bias_pct": float(np.mean(a65_bias)),
        "adult_inversions": invs,
        "max_inversions": max_inv,
        "med_runtime_ms": float(np.median([r["runtime_ms"] for r in sub])),
    }

def load_metric_rows(path: Path) -> list[dict]:
    """Per-population metric rows (per_pop_metrics.csv format) with numeric fields converted."""
    ints = {"adult_inversions", "best_step"}
    out = []
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.append({k: (v if k in ("country", "sex", "model") else int(v) if k in ints else float(v))
                        for k, v in r.items()})
    return out


def summarise_validation(rows: list[dict]) -> list[dict]:
    """Holdout summary of the validation-selected PDE configurations.

    Compares Wave-PDE-Global-Val and Wave-PDE-Const-Val (settings chosen on a
    1950-1990 -> 1991-2000 split, refitted on 1950-2000) with their default-setting
    counterparts and with Li-Lee: one Holm family of four paired comparisons.
    """
    path = RES_DIR / "validation_per_pop.csv"
    if not path.exists():
        return []
    val_rows = load_metric_rows(path)
    by = lambda rs, m: {(r["country"], r["sex"]): r for r in rs if r["model"] == m}
    out, comps = [], []
    for val_model, default_model in (("Wave-PDE-Global-Val", "Wave-PDE-Global"), ("Wave-PDE-Const-Val", "Wave-PDE-Const")):
        out.append(agg_rows([r for r in val_rows if r["model"] == val_model], val_model))
        vmap = by(val_rows, val_model)
        for base in (default_model, "Li-Lee"):
            bmap = by(rows, base)
            keys = sorted(vmap)
            diffs = np.array([vmap[k]["log_rmse"] - bmap[k]["log_rmse"] for k in keys])
            wins, losses = int(np.sum(diffs < 0)), int(np.sum(diffs > 0))
            nz = wins + losses
            comps.append({
                "comparison": f"{val_model} vs {base}",
                "median_diff_rmse": float(np.median(diffs)),
                "mean_diff_rmse": float(np.mean(diffs)),
                "wins": wins,
                "losses": losses,
                "wilcoxon_p": float(stats.wilcoxon(diffs).pvalue) if nz > 0 else 1.0,
                "sign_p": float(stats.binomtest(wins, nz, 0.5).pvalue) if nz > 0 else 1.0,
            })
    for key in ("wilcoxon_p", "sign_p"):
        for rec, adj in zip(comps, holm_adjust([c[key] for c in comps])):
            rec[key + "_holm"] = adj
    with (RES_DIR / "validation_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    with (RES_DIR / "validation_paired_tests.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(comps[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(comps)
    print("\n=== VALIDATION-SELECTED CONFIGURATIONS (holdout 2001-2016) ===")
    for r in out:
        print(f"  {r['model']:20s} | logRMSE={r['med_log_rmse']:.4f} [{r['ci_lo']:.4f},{r['ci_hi']:.4f}] "
              f"(m={r['mean_log_rmse']:.4f}) | e0={r['mean_e0_mae']:.2f}yr | a65={r['mean_a65_mae_pct']:.2f}%")
    for c in comps:
        print(f"  {c['comparison']:38s} | med={c['median_diff_rmse']:+.4f} | wins={c['wins']}/42 | "
              f"p_W(H)={c['wilcoxon_p_holm']:.4g}")
    return out


SMOOTH_METRICS = ["rough_age", "rough_age_2_39", "rough_age_40_99", "rough_age_h1", "rough_age_h16",
                  "rough_time"]


def summarise_smoothness() -> list[dict]:
    """Median roughness per model across populations, absolute and relative to Observed.

    Roughness is the mean squared second difference of the forecast log-rate surface
    along age (rough_age*, ages 2-99 so the infant cliff is excluded) or forecast
    year (rough_time); rough_age_h1 / rough_age_h16 isolate the first / last horizon. The Observed rows are the
    raw 2001-2016 holdout surfaces, so they include sampling noise: a ratio below 1
    means a model's forecasts are smoother than the noisy data, not "better".
    """
    path = RES_DIR / "smoothness_metrics.csv"
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    obs = {(r["country"], r["sex"]): r for r in rows if r["model"] == "Observed"}
    out = []
    for model in ["Observed"] + MODELS:
        sub = [r for r in rows if r["model"] == model]
        if not sub:
            continue
        rec = {"model": model, "n_pops": len(sub)}
        for m in SMOOTH_METRICS:
            rec[f"med_{m}"] = float(np.median([float(r[m]) for r in sub]))
        for m in SMOOTH_METRICS:
            ratios = [float(r[m]) / float(obs[(r["country"], r["sex"])][m]) for r in sub]
            rec[f"med_ratio_{m}"] = float(np.median(ratios))
        out.append(rec)
    with (RES_DIR / "smoothness_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()), lineterminator="\n")
        w.writeheader()
        for r in out:
            w.writerow({k: (f"{v:.6e}" if isinstance(v, float) else v) for k, v in r.items()})
    print("\n=== SMOOTHNESS (median across pops; ratio = model / observed roughness, per pop) ===")
    for r in out:
        print(f"  {r['model']:16s} | " + " | ".join(
            f"{m.replace('rough_', '')}={r['med_' + m]:.2e} (x{r['med_ratio_' + m]:.3f})" for m in SMOOTH_METRICS))
    return out



def main() -> None:
    rows = []
    with (RES_DIR / "per_pop_metrics.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "country": r["country"],
                "sex": r["sex"],
                "model": r["model"],
                "n_params_eff": float(r["n_params_eff"]),
                "log_rmse": float(r["log_rmse"]),
                "rw_mse_1e4": float(r["rw_mse_1e4"]),
                "rate_mape": float(r["rate_mape"]),
                "mean_log_bias": float(r["mean_log_bias"]),
                "agg_rate_bias_pct": float(r["agg_rate_bias_pct"]),
                "e0_mae": float(r["e0_mae"]),
                "e0_bias": float(r["e0_bias"]),
                "a65_mae_pct": float(r["a65_mae_pct"]),
                "a65_bias_pct": float(r["a65_bias_pct"]),
                "adult_inversions": int(r["adult_inversions"]),
                "runtime_ms": float(r["runtime_ms"]),
            })

    overall = [agg_rows([r for r in rows if r["model"] == m], m) for m in MODELS]
    with (RES_DIR / "summary_overall.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(overall[0].keys()))
        w.writeheader()
        w.writerows(overall)

    by_sex = []
    for sex in ("Female", "Male"):
        for m in MODELS:
            rec = agg_rows([r for r in rows if r["sex"] == sex and r["model"] == m], m)
            by_sex.append({"sex": sex, **rec})
    with (RES_DIR / "summary_by_sex.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(by_sex[0].keys()))
        w.writeheader()
        w.writerows(by_sex)

    # Paired tests across 42 populations comparing Wave-PDE-Global against every other model (one Holm family)
    gl_map = {(r["country"], r["sex"]): r["log_rmse"] for r in rows if r["model"] == "Wave-PDE-Global"}
    keys = sorted(gl_map.keys())
    paired = []
    raw_wp, raw_sp = [], []
    for b in [m for m in MODELS if m != "Wave-PDE-Global"]:
        b_map = {(r["country"], r["sex"]): r["log_rmse"] for r in rows if r["model"] == b}
        diffs = np.array([gl_map[k] - b_map[k] for k in keys])
        wins = int(np.sum(diffs < 0))
        losses = int(np.sum(diffs > 0))
        nz = wins + losses
        wp = float(stats.wilcoxon(diffs, alternative="two-sided").pvalue) if nz > 0 else 1.0
        sp = float(stats.binomtest(wins, nz, 0.5).pvalue) if nz > 0 else 1.0
        raw_wp.append(wp)
        raw_sp.append(sp)
        paired.append({
            "comparison": f"Wave-PDE-Global vs {b}",
            "baseline": b,
            "n_pops": len(keys),
            "median_diff_rmse": float(np.median(diffs)),
            "mean_diff_rmse": float(np.mean(diffs)),
            "wins_global": wins,
            "losses_global": losses,
            "wilcoxon_p": wp,
            "sign_p": sp,
        })
    wa, sa = holm_adjust(raw_wp), holm_adjust(raw_sp)
    for rec, wp, sp in zip(paired, wa, sa):
        rec["wilcoxon_p_holm"] = wp
        rec["sign_p_holm"] = sp
    with (RES_DIR / "paired_tests.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(paired[0].keys()))
        w.writeheader()
        w.writerows(paired)

    print("=== OVERALL HOLDOUT (2001-2016, ages 0-99, 42 pops, 67,200 cells) ===")
    for r in overall:
        print(
            f"  {r['model']:16s} | p={r['n_params_eff']:5.1f} | "
            f"logRMSE={r['med_log_rmse']:.4f} [{r['ci_lo']:.4f},{r['ci_hi']:.4f}] (m={r['mean_log_rmse']:.4f}) | "
            f"RW={r['mean_rw_mse_1e4']:6.2f} | e0={r['mean_e0_mae']:.2f}yr ({r['mean_e0_bias']:+.2f}) | "
            f"a65={r['mean_a65_mae_pct']:.2f}% ({r['mean_a65_bias_pct']:+.2f}%) | "
            f"inv={r['adult_inversions']:4d} | t={r['med_runtime_ms']:.0f}ms"
        )
    print("\n=== PAIRED TESTS (Wave-PDE-Global vs Baselines, neg favours Global) ===")
    for r in paired:
        print(
            f"  {r['comparison']:35s} | med={r['median_diff_rmse']:+.4f} | "
            f"wins={r['wins_global']:2d}/42 | p_W(H)={r['wilcoxon_p_holm']:.4g} | p_S(H)={r['sign_p_holm']:.4g}"
        )
    summarise_smoothness()
    summarise_validation(rows)


if __name__ == "__main__":
    main()
