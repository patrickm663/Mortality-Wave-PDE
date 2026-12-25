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


def boot_ci_median(sub: list[dict], n_boot: int = 20_000, seed: int = 42) -> tuple[float, float]:
    """Resample countries intact, including both sexes when pooled."""
    countries = sorted({r["country"] for r in sub})
    sexes = sorted({r["sex"] for r in sub})
    values = {(r["country"], r["sex"]): float(r["log_rmse"]) for r in sub}
    assert len(values) == len(sub) == len(countries) * len(sexes)
    vals = np.array([[values[c, s] for s in sexes] for c in countries])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    meds = np.median(vals[idx], axis=(1, 2))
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
    lo, hi = boot_ci_median(sub)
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


# Anchors without a temporal lag: the raw jump-off curve and its age-only smoothings. Three-year
# averages trail the jump-off year, which biases forecasts whenever mortality is trending.
LAG_FREE_ANCHORS = ["raw", "wh1", "wh10", "wh100", "wh1000"]

ANCHORED_MODELS = ["Wave-PDE-Global", "Wave-PDE-UDE", "Wave-PDE-Const", "Li-Lee-JO", "LC-Full-JO",
                   "LC-Recent-JO", "Naive-Last"]


def summarise_anchors(rows: list[dict]) -> list[dict]:
    """Smoothed-anchor experiment: pick each model's anchor on validation, report it on test.

    Reads results/anchor_per_pop.csv (scripts/run_anchor_smoothing.jl). Two selection
    rules are applied on the validation split, with ties keeping the raw curve:
    "selected" takes the lowest median log-RMSE over all anchors; "selected_lagfree"
    takes the lowest composite score (mean of the median log-RMSE, mean e0 MAE and
    mean a65 MAE, each as a ratio to the raw anchor's) over the lag-free anchors only.
    Each is compared with the raw curve on the 2001-2016 holdout. Roughness is reported relative to the observed holdout
    surface. Paired tests (selected vs raw per model, Wave-PDE-Global with its
    selected anchor vs Li-Lee, and the raw-anchor Wave-PDE-Global vs the best
    smoothed-anchor factor model) form one Holm family.
    """
    path = RES_DIR / "anchor_per_pop.csv"
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        ar = list(csv.DictReader(f))
    for r in ar:
        for k in ("log_rmse", "e0_mae", "a65_mae_pct", "rough_age_40_99", "rough_age_h1", "rough_age_h16"):
            r[k] = float(r[k])
        r["adult_inversions"] = int(r["adult_inversions"])
    obs = {}
    with (RES_DIR / "smoothness_metrics.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["model"] == "Observed":
                obs[(r["country"], r["sex"])] = r
    anchors = list(dict.fromkeys(r["anchor"] for r in ar))
    pick = lambda split, model, anchor: {(r["country"], r["sex"]): r for r in ar
                                         if r["split"] == split and r["model"] == model and r["anchor"] == anchor}
    val_rows, summary, comps, comps_lf = [], [], [], []
    for m in ANCHORED_MODELS:
        vals = {a: pick("validation", m, a).values() for a in anchors}
        meds = {a: float(np.median([r["log_rmse"] for r in vals[a]])) for a in anchors}
        e0s = {a: float(np.mean([r["e0_mae"] for r in vals[a]])) for a in anchors}
        a65s = {a: float(np.mean([r["a65_mae_pct"] for r in vals[a]])) for a in anchors}
        comp = {a: (meds[a] / meds["raw"] + e0s[a] / e0s["raw"] + a65s[a] / a65s["raw"]) / 3 for a in anchors}
        for a in anchors:
            val_rows.append({"model": m, "anchor": a, "median_val_log_rmse": meds[a], "mean_val_e0_mae": e0s[a],
                             "mean_val_a65_mae_pct": a65s[a], "composite_score": comp[a]})
        best = min(anchors, key=lambda a: (meds[a], a != "raw"))
        best_lf = min(LAG_FREE_ANCHORS, key=lambda a: (round(comp[a], 12), a != "raw"))
        for label, a in (("raw", "raw"), ("selected", best), ("selected_lagfree", best_lf)):
            t = pick("test", m, a)
            ks = sorted(t)
            ratio = lambda col: float(np.median([t[k][col] / float(obs[k][col]) for k in ks]))
            summary.append({
                "model": m, "anchor_role": label, "anchor": a,
                "median_val_log_rmse": meds[a],
                "median_test_log_rmse": float(np.median([t[k]["log_rmse"] for k in ks])),
                "mean_test_log_rmse": float(np.mean([t[k]["log_rmse"] for k in ks])),
                "mean_e0_mae": float(np.mean([t[k]["e0_mae"] for k in ks])),
                "mean_a65_mae_pct": float(np.mean([t[k]["a65_mae_pct"] for k in ks])),
                "adult_inversions": int(sum(t[k]["adult_inversions"] for k in ks)),
                "rough_ratio_40_99": ratio("rough_age_40_99"),
                "rough_ratio_h1": ratio("rough_age_h1"),
                "rough_ratio_h16": ratio("rough_age_h16"),
            })
        if best != "raw":
            sel, raw = pick("test", m, best), pick("test", m, "raw")
            comps.append((f"{m} [{best}] vs {m} [raw]", sel, raw))
        if best_lf != "raw":
            comps_lf.append((f"{m} [{best_lf}] vs {m} [raw]", pick("test", m, best_lf), pick("test", m, "raw")))
    gl_best = next(r["anchor"] for r in summary if r["model"] == "Wave-PDE-Global" and r["anchor_role"] == "selected")
    li = {(r["country"], r["sex"]): {"log_rmse": r["log_rmse"]} for r in rows if r["model"] == "Li-Lee"}
    comps.append((f"Wave-PDE-Global [{gl_best}] vs Li-Lee", pick("test", "Wave-PDE-Global", gl_best), li))
    # The PDE as published (raw anchor) against the best factor model given its selected smoothed anchor
    jo_best = min((r for r in summary if r["anchor_role"] == "selected" and r["model"].endswith("-JO")),
                  key=lambda r: r["median_test_log_rmse"])
    comps.append((f"Wave-PDE-Global [raw] vs {jo_best['model']} [{jo_best['anchor']}]",
                  pick("test", "Wave-PDE-Global", "raw"), pick("test", jo_best["model"], jo_best["anchor"])))
    lf = {r["model"]: r["anchor"] for r in summary if r["anchor_role"] == "selected_lagfree"}
    comps_lf.append((f"Wave-PDE-Global [{lf['Wave-PDE-Global']}] vs Li-Lee-JO [{lf['Li-Lee-JO']}]",
                     pick("test", "Wave-PDE-Global", lf["Wave-PDE-Global"]), pick("test", "Li-Lee-JO", lf["Li-Lee-JO"])))
    comps_lf.append((f"Wave-PDE-Global [{lf['Wave-PDE-Global']}] vs Li-Lee", pick("test", "Wave-PDE-Global", lf["Wave-PDE-Global"]), li))
    tests = []
    for family, fam_comps in (("logrmse_selection", comps), ("lagfree_composite_selection", comps_lf)):
        fam = []
        for name, a_map, b_map in fam_comps:
            ks = sorted(a_map)
            d = np.array([a_map[k]["log_rmse"] - b_map[k]["log_rmse"] for k in ks])
            wins, losses = int(np.sum(d < 0)), int(np.sum(d > 0))
            nz = wins + losses
            fam.append({"family": family, "comparison": name, "median_diff_rmse": float(np.median(d)),
                        "mean_diff_rmse": float(np.mean(d)), "wins": wins, "losses": losses,
                        "wilcoxon_p": float(stats.wilcoxon(d).pvalue) if nz > 0 else 1.0})
        for rec, adj in zip(fam, holm_adjust([t["wilcoxon_p"] for t in fam])):
            rec["wilcoxon_p_holm"] = adj
        tests.extend(fam)
    for name, recs in (("anchor_validation.csv", val_rows), ("anchor_summary.csv", summary), ("anchor_paired_tests.csv", tests)):
        with (RES_DIR / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(recs[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(recs)
    print("\n=== SMOOTHED ANCHORS (selected on 1991-2000, scored on 2001-2016) ===")
    for r in summary:
        print(f"  {r['model']:16s} {r['anchor_role']:8s} {r['anchor']:11s} | val={r['median_val_log_rmse']:.4f} | "
              f"test med={r['median_test_log_rmse']:.4f} mean={r['mean_test_log_rmse']:.4f} | e0={r['mean_e0_mae']:.2f} "
              f"a65={r['mean_a65_mae_pct']:.2f}% | inv={r['adult_inversions']:5d} | rough h1={r['rough_ratio_h1']:.3f} "
              f"h16={r['rough_ratio_h16']:.4f} 40-99={r['rough_ratio_40_99']:.4f}")
    for t in tests:
        print(f"  {t['comparison']:48s} | med={t['median_diff_rmse']:+.4f} | wins={t['wins']}/42 | p_W(H)={t['wilcoxon_p_holm']:.4g}")
    return summary


def summarise_multistart(rows: list[dict]) -> list[dict]:
    """Seed variability of Wave-PDE-Global, and two seed-free alternatives.

    Reads results/multistart_fits.csv and results/multistart_per_pop.csv
    (scripts/run_multistart_global.jl). For each sex: spread of the median
    log-RMSE across seeds, the published seed's rank, the rank correlation between
    training loss and holdout error, and per-population variability. Two
    alternatives that never look at the holdout are scored on all 42 populations:
    best-of-starts (lowest training loss per sex) and the 20-fit ensemble. Paired
    tests (each against the published fit and against Li-Lee) form one Holm family.
    """
    fits_path, pop_path = RES_DIR / "multistart_fits.csv", RES_DIR / "multistart_per_pop.csv"
    if not (fits_path.exists() and pop_path.exists()):
        return []
    with fits_path.open("r", encoding="utf-8") as f:
        fits = list(csv.DictReader(f))
    with pop_path.open("r", encoding="utf-8") as f:
        pops = list(csv.DictReader(f))
    for r in pops:
        for k in ("log_rmse", "e0_mae", "a65_mae_pct"):
            r[k] = float(r[k])
    by = lambda sex, seed: {r["country"]: r for r in pops if r["sex"] == sex and r["seed"] == seed}
    # Consistency: published seeds must reproduce the committed benchmark rows
    committed = {(r["country"], r["sex"]): r for r in rows if r["model"] == "Wave-PDE-Global"}
    published = {f["sex"]: f["seed"] for f in fits if f["published"] == "true"}
    n_match = sum(abs(by(sex, published[sex])[c]["log_rmse"] - committed[(c, sex)]["log_rmse"]) < 5e-7
                  for sex in published for c in by(sex, published[sex]))
    summary, chosen = [], {}
    for sex in ("Female", "Male"):
        sfits = [f for f in fits if f["sex"] == sex]
        seeds = [f["seed"] for f in sfits]
        med = {sd: float(np.median([r["log_rmse"] for r in by(sex, sd).values()])) for sd in seeds}
        loss = {f["seed"]: float(f["train_loss"]) for f in sfits}
        best = min(seeds, key=lambda sd: loss[sd])
        chosen[sex] = {"published": published[sex], "best_of_starts": best, "ensemble": "ensemble"}
        rho = float(stats.spearmanr([loss[sd] for sd in seeds], [med[sd] for sd in seeds]).statistic)
        per_pop = by(sex, seeds[0]).keys()
        rel_range = [(max(by(sex, sd)[c]["log_rmse"] for sd in seeds) - min(by(sex, sd)[c]["log_rmse"] for sd in seeds))
                     / float(np.median([by(sex, sd)[c]["log_rmse"] for sd in seeds])) for c in per_pop]
        vals = np.array(list(med.values()))
        summary.append({
            "scope": sex, "n_seeds": len(seeds),
            "median_log_rmse_min": float(vals.min()), "median_log_rmse_median": float(np.median(vals)),
            "median_log_rmse_max": float(vals.max()), "median_log_rmse_sd": float(vals.std(ddof=1)),
            "published_median_log_rmse": med[published[sex]],
            "published_rank": int(sorted(vals).index(med[published[sex]]) + 1),
            "spearman_trainloss_vs_test": rho,
            "pops_range_over_1pct": int(sum(x > 0.01 for x in rel_range)),
            "max_pop_relative_range": float(max(rel_range)),
            "best_of_starts_seed": best,
            "best_of_starts_median_log_rmse": med[best],
            "ensemble_median_log_rmse": float(np.median([r["log_rmse"] for r in by(sex, "ensemble").values()])),
        })
    def combined(role):
        rs = [r for sex in ("Female", "Male") for r in by(sex, chosen[sex][role]).values()]
        return {(r["country"], sex): r for sex in ("Female", "Male") for r in by(sex, chosen[sex][role]).values()}, rs
    for role in ("published", "best_of_starts", "ensemble"):
        _, rs = combined(role)
        summary.append({"scope": f"All 42: {role}", "n_seeds": len(rs),
                        "median_log_rmse_median": float(np.median([r["log_rmse"] for r in rs])),
                        "mean_e0_mae": float(np.mean([r["e0_mae"] for r in rs])),
                        "mean_a65_mae_pct": float(np.mean([r["a65_mae_pct"] for r in rs]))})
    li = {(r["country"], r["sex"]): r for r in rows if r["model"] == "Li-Lee"}
    tests = []
    for role in ("best_of_starts", "ensemble"):
        a, _ = combined(role)
        for base_name, b in (("published", combined("published")[0]), ("Li-Lee", li)):
            ks = sorted(a)
            d = np.array([a[k]["log_rmse"] - b[k]["log_rmse"] for k in ks])
            wins, losses = int(np.sum(d < 0)), int(np.sum(d > 0))
            nz = wins + losses
            tests.append({"comparison": f"Wave-PDE-Global {role} vs {base_name}", "median_diff_rmse": float(np.median(d)),
                          "wins": wins, "losses": losses,
                          "wilcoxon_p": float(stats.wilcoxon(d).pvalue) if nz > 0 else 1.0})
    for rec, adj in zip(tests, holm_adjust([t["wilcoxon_p"] for t in tests])):
        rec["wilcoxon_p_holm"] = adj
    keys = sorted({k for r in summary for k in r}, key=lambda k: (k != "scope", k))
    with (RES_DIR / "multistart_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    with (RES_DIR / "multistart_paired_tests.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tests[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(tests)
    print(f"\n=== WAVE-PDE-GLOBAL MULTI-START (published seeds reproduce {n_match}/42 committed rows) ===")
    for r in summary:
        print("  " + " | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    for t in tests:
        print(f"  {t['comparison']:44s} | med={t['median_diff_rmse']:+.4f} | wins={t['wins']}/42 | p_W(H)={t['wilcoxon_p_holm']:.4g}")
    return summary


SHAPE_MODELS = ["Wave-PDE-Global", "Wave-PDE-UDE", "Wave-PDE-Const", "Li-Lee", "LC-Full", "Naive-Last"]


def summarise_shape() -> list[dict]:
    """Does diffusion flatten genuine age structure? (scripts/run_shape_check.jl)

    For each model, sex and horizon: observed and forecast median hump excess (the
    young-adult hump's height above the adult Gompertz line, in log units), the
    median signed and absolute error of the forecast excess, the median shift in
    hump peak age, and the median ratio of forecast to observed adult slope. Errors
    are differences rather than ratios because some female humps are near zero.
    At h = 16, paired Wilcoxon tests compare Wave-PDE-Global's absolute hump error
    with Naive-Last's and Li-Lee's (one Holm family).
    """
    path = RES_DIR / "shape_per_pop.csv"
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        rs = list(csv.DictReader(f))
    for r in rs:
        for k in ("hump_excess", "adult_slope", "obs_hump_excess", "obs_adult_slope"):
            r[k] = float(r[k])
        for k in ("horizon", "peak_age", "obs_peak_age"):
            r[k] = int(r[k])
    out = []
    for m in SHAPE_MODELS:
        for sex in ("Female", "Male"):
            for h in (1, 8, 16):
                sub = [r for r in rs if r["model"] == m and r["sex"] == sex and r["horizon"] == h]
                d = np.array([r["hump_excess"] - r["obs_hump_excess"] for r in sub])
                out.append({
                    "model": m, "sex": sex, "horizon": h,
                    "obs_median_hump_excess": float(np.median([r["obs_hump_excess"] for r in sub])),
                    "fc_median_hump_excess": float(np.median([r["hump_excess"] for r in sub])),
                    "median_hump_error": float(np.median(d)),
                    "median_abs_hump_error": float(np.median(np.abs(d))),
                    "median_peak_age_shift": float(np.median([r["peak_age"] - r["obs_peak_age"] for r in sub])),
                    "median_slope_ratio": float(np.median([r["adult_slope"] / r["obs_adult_slope"] for r in sub])),
                })
    at16 = lambda m: {(r["country"], r["sex"]): abs(r["hump_excess"] - r["obs_hump_excess"])
                      for r in rs if r["model"] == m and r["horizon"] == 16}
    g = at16("Wave-PDE-Global")
    tests = []
    for base in ("Naive-Last", "Li-Lee"):
        b = at16(base)
        ks = sorted(g)
        d = np.array([g[k] - b[k] for k in ks])
        wins, losses = int(np.sum(d < 0)), int(np.sum(d > 0))
        tests.append({"comparison": f"|hump error| at h=16: Wave-PDE-Global vs {base}", "median_diff": float(np.median(d)),
                      "wins": wins, "losses": losses, "wilcoxon_p": float(stats.wilcoxon(d).pvalue)})
    for rec, adj in zip(tests, holm_adjust([t["wilcoxon_p"] for t in tests])):
        rec["wilcoxon_p_holm"] = adj
    with (RES_DIR / "shape_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    with (RES_DIR / "shape_paired_tests.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tests[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(tests)
    print("\n=== AGE-SHAPE PRESERVATION (hump excess in log units; forecast minus observed) ===")
    for r in out:
        print(f"  {r['model']:16s} {r['sex']:6s} h={r['horizon']:2d} | obs {r['obs_median_hump_excess']:.3f} fc {r['fc_median_hump_excess']:.3f} | "
              f"err {r['median_hump_error']:+.3f} |err| {r['median_abs_hump_error']:.3f} | peak shift {r['median_peak_age_shift']:+.1f} | slope ratio {r['median_slope_ratio']:.3f}")
    for t in tests:
        print(f"  {t['comparison']:52s} | med={t['median_diff']:+.3f} | smaller for Global in {t['wins']}/42 | p_W(H)={t['wilcoxon_p_holm']:.4g}")
    return out


def summarise_hump_masks(rows: list[dict]) -> list[dict]:
    """Hump-preserving gating masks (scripts/run_hump_masks.jl).

    For each model, mask variant and split: median log-RMSE, mean e0 and a65 MAE,
    median absolute hump error (all 42 populations and by sex), median signed male
    hump error, median peak-age shift and slope ratio, and roughness relative to
    the default masks. Each model's variant is selected on validation by the mean
    of its median log-RMSE and median absolute hump error, each as a ratio to the
    default masks (ties keep the default). On test the selected variant is compared
    with the default by paired Wilcoxon tests on log-RMSE and absolute hump error
    (one Holm family).
    """
    path = RES_DIR / "hump_masks_per_pop.csv"
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        rs = list(csv.DictReader(f))
    for r in rs:
        for k in ("log_rmse", "e0_mae", "a65_mae_pct", "hump_excess", "obs_hump_excess", "adult_slope",
                  "obs_adult_slope", "rough_age_end", "rough_age_40_99"):
            r[k] = float(r[k])
        r["herr"] = r["hump_excess"] - r["obs_hump_excess"]
    # Consistency: default masks on test reproduce the benchmark and shape-check rows
    ppm = {(r["country"], r["sex"], r["model"]): r["log_rmse"] for r in rows}
    shp = {}
    if (RES_DIR / "shape_per_pop.csv").exists():
        with (RES_DIR / "shape_per_pop.csv").open("r", encoding="utf-8") as f:
            shp = {(r["country"], r["sex"], r["model"]): float(r["hump_excess"]) for r in csv.DictReader(f) if r["horizon"] == "16"}
    dflt = [r for r in rs if r["split"] == "test" and r["variant"] == "default"]
    n_rmse = sum(abs(r["log_rmse"] - ppm[(r["country"], r["sex"], r["model"])]) < 5e-7 for r in dflt)
    n_hump = sum(abs(r["hump_excess"] - shp.get((r["country"], r["sex"], r["model"]), float("nan"))) < 5e-7 for r in dflt)
    variants = list(dict.fromkeys(r["variant"] for r in rs))
    sel = lambda split, model, v: [r for r in rs if r["split"] == split and r["model"] == model and r["variant"] == v]
    out, tests = [], []
    for model in ("Wave-PDE-Global", "Wave-PDE-Const"):
        stat = {}
        for split in ("validation", "test"):
            base = sel(split, model, "default")
            for v in variants:
                g = sel(split, model, v)
                rec = {"model": model, "split": split, "variant": v,
                       "median_log_rmse": float(np.median([r["log_rmse"] for r in g])),
                       "mean_e0_mae": float(np.mean([r["e0_mae"] for r in g])),
                       "mean_a65_mae_pct": float(np.mean([r["a65_mae_pct"] for r in g])),
                       "median_abs_hump_error": float(np.median([abs(r["herr"]) for r in g])),
                       "median_abs_hump_error_female": float(np.median([abs(r["herr"]) for r in g if r["sex"] == "Female"])),
                       "median_abs_hump_error_male": float(np.median([abs(r["herr"]) for r in g if r["sex"] == "Male"])),
                       "median_hump_error_male": float(np.median([r["herr"] for r in g if r["sex"] == "Male"])),
                       "median_peak_shift": float(np.median([int(r["peak_age"]) - int(r["obs_peak_age"]) for r in g])),
                       "median_slope_ratio": float(np.median([r["adult_slope"] / r["obs_adult_slope"] for r in g])),
                       "rough_end_vs_default": float(np.median([r["rough_age_end"] for r in g]) / np.median([r["rough_age_end"] for r in base])),
                       "rough_40_99_vs_default": float(np.median([r["rough_age_40_99"] for r in g]) / np.median([r["rough_age_40_99"] for r in base]))}
                stat[(split, v)] = rec
        d = stat[("validation", "default")]
        for v in variants:
            r = stat[("validation", v)]
            r["composite_score"] = (r["median_log_rmse"] / d["median_log_rmse"] + r["median_abs_hump_error"] / d["median_abs_hump_error"]) / 2
        best = min(variants, key=lambda v: (round(stat[("validation", v)]["composite_score"], 12), v != "default"))
        for (split, v), rec in stat.items():
            rec["selected"] = v == best
            out.append(rec)
        if best != "default":
            a = {(r["country"], r["sex"]): r for r in sel("test", model, best)}
            b = {(r["country"], r["sex"]): r for r in sel("test", model, "default")}
            for metric, key in (("log-RMSE", lambda r: r["log_rmse"]), ("|hump error|", lambda r: abs(r["herr"]))):
                ks = sorted(a)
                dd = np.array([key(a[k]) - key(b[k]) for k in ks])
                wins, losses = int(np.sum(dd < 0)), int(np.sum(dd > 0))
                tests.append({"comparison": f"{model} [{best}] vs [default]: {metric}", "median_diff": float(np.median(dd)),
                              "wins": wins, "losses": losses,
                              "wilcoxon_p": float(stats.wilcoxon(dd).pvalue) if wins + losses > 0 else 1.0})
    for rec, adj in zip(tests, holm_adjust([t["wilcoxon_p"] for t in tests])):
        rec["wilcoxon_p_holm"] = adj
    keys = list(out[0].keys())
    for r in out:
        r.setdefault("composite_score", "")
    with (RES_DIR / "hump_masks_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys + ["selected"] if "selected" not in keys else keys, lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    if tests:
        with (RES_DIR / "hump_masks_paired_tests.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(tests[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(tests)
    print(f"\n=== HUMP-PRESERVING MASKS (default test rows reproduce {n_rmse}/{len(dflt)} benchmark and {n_hump}/{len(dflt)} shape-check values) ===")
    for r in out:
        flag = " *" if r["selected"] else ""
        comp = f" score={r['composite_score']:.3f}" if r["split"] == "validation" else ""
        print(f"  {r['model']:16s} {r['split']:10s} {r['variant']:7s}{flag:2s} logRMSE={r['median_log_rmse']:.4f} |hump|={r['median_abs_hump_error']:.3f} "
              f"(F {r['median_abs_hump_error_female']:.3f}, M {r['median_abs_hump_error_male']:.3f}) Merr={r['median_hump_error_male']:+.3f} "
              f"peak={r['median_peak_shift']:+.0f} slope={r['median_slope_ratio']:.3f} e0={r['mean_e0_mae']:.2f} rough40={r['rough_40_99_vs_default']:.2f}{comp}")
    for t in tests:
        print(f"  {t['comparison']:52s} | med={t['median_diff']:+.4f} | wins={t['wins']}/42 | p_W(H)={t['wilcoxon_p_holm']:.4g}")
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
        w = csv.DictWriter(f, fieldnames=list(overall[0].keys()), lineterminator="\n")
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
    summarise_anchors(rows)
    summarise_multistart(rows)
    summarise_shape()
    summarise_hump_masks(rows)


if __name__ == "__main__":
    main()
