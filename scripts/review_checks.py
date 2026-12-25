"""Paired country bootstrap, profile diagnostics and raw-rate influence."""
import csv
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "results"


def read(name):
    with (RES / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (RES / f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def panel(rows, model, metric):
    subset = [r for r in rows if r["model"] == model]
    by = {(r["country"], r["sex"]): float(r[metric]) for r in subset}
    assert len(by) == len(subset) == 42 and set(by) == set(KEYS)
    a = np.array([by[k] for k in KEYS]).reshape(21, 2)
    assert np.isfinite(a).all()
    return a


def interval(a, fn):
    samples = fn(a[DRAW], axis=(1, 2))
    return [round(x, 7) for x in (fn(a), *np.percentile(samples, [2.5, 97.5]))]


def compare(rows, name, ref, metrics):
    result = []
    for model in sorted({r["model"] for r in rows} - {ref}):
        for metric, fn in metrics.items():
            d = panel(rows, ref, metric) - panel(rows, model, metric)
            point, lo, hi = interval(d, fn)
            result.append(dict(sample=name, reference=ref, comparator=model, metric=metric,
                               statistic=fn.__name__, difference=point, lower=lo, upper=hi))
    return result


def diagnostics():
    influence = []
    for m in sorted({r["model"] for r in MAIN}):
        a = panel(MAIN, m, "rw_mse_1e4").ravel()
        c, sex = KEYS[a.argmax()]
        influence.append(dict(model=m, median=np.median(a), p90=np.percentile(a, 90),
                              maximum=a.max(), country=c, sex=sex, share=a.max()/a.sum(),
                              mean_without_max=(a.sum()-a.max())/41))
    save("rate_influence", influence)
    p = read("profile_identifiability")
    mults = read("country_wave_multipliers")
    fields = read("global_wave_profiles")
    audit = []
    for c, s in KEYS:
        profile = sorted((float(r["v0_fixed"]), float(r["loss"])) for r in p
                         if (r["country"], r["sex"]) == (c, s))
        v, loss = np.array(profile).T
        assert len(v) == 15 and np.isfinite(loss).all()
        close = v[loss <= 1.01*loss.min()]
        params, = [r for r in mults if (r["country"], r["sex"]) == (c, s)]
        for year in (1960, 1980, 2000, 2016):
            age, speed = np.array(sorted((int(r["age"]), float(r[f"v_{year}"]))
                                  for r in fields if r["sex"] == s and int(r["age"]) >= 40)).T
            assert len(age) == 60
            speed *= float(params["alpha_wave"])
            num = 0.5*np.minimum(speed, 1)/(1+np.exp((30-age)/6))
            audit.append(dict(country=c, sex=s, year=year, capped=int(sum(speed > 1)),
                              peak=speed.max(), D=float(params["D_global"]), D_num=np.median(num),
                              near_span=np.ptp(close), monotone=int(all(np.diff(loss) >= 0)
                                                                or all(np.diff(loss) <= 0))))
            if year in (2000, 2016):
                numerical[year].extend(num)
    save("velocity_audit", audit)
    for y, vals in numerical.items():
        print(y, "numerical", np.median(vals), "capped", sum(r["capped"] for r in audit if r["year"] == y))
    print("span", np.median([r["near_span"] for r in audit]), "monotone", sum(r["monotone"] for r in audit)//4)
    for sex in ("Female", "Male", "Both"):
        subset = [r for r in mults if sex in (r["sex"], "Both")]
        for pair in (("v0_const", "r_inf_const"), ("alpha_wave", "beta_sink"), ("alpha_wave", "r_inf_global")):
            print(sex, pair, np.corrcoef([[float(r[k]) for r in subset] for k in pair])[0, 1])


def rolling(rows):
    assert len(rows) == 1344
    results, pairs = [], []
    for origin in range(1980, 2001, 5):
        sub = [r for r in rows if int(r["origin"]) == origin]
        assert len(sub) == (8 if origin == 2000 else 6)*42
        reference = panel(sub, "Global", "observed_temp")
        assert np.all(reference > 0)
        for model in {r["model"] for r in sub}:
            assert np.array_equal(reference, panel(sub, model, "observed_temp"))
        if origin == 2000:
            for model, saved in [("Global", "Wave-PDE-Global"), ("Li-Lee", "Li-Lee"),
                                 ("Naive", "Naive-Last")]:
                # Pooled optima may differ slightly across CPU architectures.
                limit = 0.01 if model == "Global" else 1e-6
                diff = panel(sub, model, "log_rmse") - panel(MAIN, saved, "log_rmse")
                assert np.mean(abs(diff)) < limit
        for r in sub:
            r["temp_ape"] = abs(float(r["temp_bias_pct"]))
        metrics = dict(METRICS, temp_ape=np.mean)
        pairs += compare(sub, origin, "Global", metrics)
        matched = [r for r in sub if r["model"] in ("Global-WH", "Li-Lee-WH")]
        pairs += compare(matched, origin, "Global-WH", metrics)
        for model in sorted({r["model"] for r in sub}):
            def get(k):
                return panel(sub, model, k)
            y, pred = get("observed_temp"), get("predicted_temp")
            assert np.allclose(100*(pred/y-1), get("temp_bias_pct"))
            results.append(dict(origin=origin, model=model, median_log_rmse=np.median(get("log_rmse")),
                                e0_mae=get("e0_mae").mean(), a65_mape=get("a65_mae_pct").mean(),
                                temp_mape=get("temp_ape").mean(), temp_bias=get("temp_bias_pct").mean(),
                                temp_aggregate=100*(pred.sum()/y.sum()-1), rough=np.median(get("rough_ratio")),
                                male_hump=np.median(get("hump_error")[:, 1]), inv=int(get("inversions").sum())))
    save("revision_summary", results)
    save("revision_pairs", pairs)


if __name__ == "__main__":
    MAIN = read("per_pop_metrics")
    KEYS = sorted({(r["country"], r["sex"]) for r in MAIN})
    assert KEYS == [(c, s) for c in sorted({c for c, _ in KEYS}) for s in ("Female", "Male")]
    DRAW = np.random.default_rng(42).integers(21, size=(20000, 21))
    METRICS = dict(log_rmse=np.median, e0_mae=np.mean, a65_mae_pct=np.mean)
    numerical = {2000: [], 2016: []}
    diagnostics()
    smooth = [r for r in read("anchor_per_pop") if r["split"] == "test" and r["anchor"] == "wh10"]
    save("cluster_pairs", compare(MAIN, "benchmark", "Wave-PDE-Global", METRICS)
         + compare(smooth, "wh10", "Wave-PDE-Global", METRICS))
    rolling(read("revision_per_pop"))
