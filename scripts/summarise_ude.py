"""Compare matched country-sex forecasts and measure symbolic support stability."""
from itertools import combinations
import numpy as np
from summarise_fields import read, save

MODELS = ("Neural", "Velocity", "Reaction", "Both", "Refit", "Const")
TERMS = ("x", "s", "xx", "xs", "ss", "xxx", "xxs", "xss", "sss")


def key(r):
    return r["country"], r["sex"], int(r["start"])


def supports():
    paths = read("ude_paths")
    assert len(paths) == 126*2*10
    selected = {}
    groups = {}
    for r in paths:
        k = (*key(r), r["field"])
        groups.setdefault(k, []).append(r)
        if int(r["selected"]):
            assert k not in selected
            selected[k] = r
    assert len(groups) == len(selected) == 252
    for k, group in groups.items():
        assert sorted(int(r["terms"]) for r in group) == list(range(1, 11))
        best = max(float(r["r2"]) for r in group)
        assert int(selected[k]["terms"]) == min(int(r["terms"]) for r in group
                                                 if float(r["r2"]) >= best-0.01)
    return selected


def support(row):
    return frozenset(t for t in TERMS if float(row[t]) != 0)


def stability(selected, pairs):
    rows = []
    for field in ("v", "r"):
        for country, sex in pairs:
            sub = [selected[country, sex, i, field] for i in (1, 2, 3)]
            sets = list(map(support, sub))
            overlap = [len(a & b)/len(a | b) if a | b else 1.
                       for a, b in combinations(sets, 2)]
            rows.append(dict(country=country, sex=sex, field=field,
                             identical=int(len(set(sets)) == 1), jaccard=np.mean(overlap),
                             **{t: sum(t in s for s in sets) for t in TERMS}))
    save("ude_stability", rows)
    for field in ("v", "r"):
        for sex in ("Female", "Male", "All"):
            s = [r for r in rows if r["field"] == field and sex in ("All", r["sex"])]
            a = [r for r in selected.values() if r["field"] == field and sex in ("All", r["sex"])]
            assert len(a) == 3*len(s)
            print(field, sex, "identical", sum(r["identical"] for r in s),
                  "mean overlap", round(np.mean([r["jaccard"] for r in s]), 4),
                  "distinct supports", len(set(map(support, a))),
                  "medians", [round(float(np.median([float(r[t]) for r in a])), 6)
                              for t in ("terms", "r2", "train_rmse", "future_rmse")])


def main():
    selected = supports()
    fits = read("ude_refits")
    keys = {key(r) for r in fits}
    teachers = read("ude_fits")
    seeds = {key(r): r["seed"] for r in teachers}
    assert len(teachers) == 126 and set(seeds) == keys
    assert all(seeds[key(r)] == r["seed"] for r in fits + list(selected.values()))
    pairs = sorted({k[:2] for k in keys})
    assert len(fits) == len(keys) == 126 and len(pairs) == 42
    assert len({c for c, _ in pairs}) == 21
    assert {s for _, s in pairs} == {"Female", "Male"}
    stability(selected, pairs)
    for r in fits:
        count = 5
        for field in ("v", "r"):
            active = support(selected[(*key(r), field)])
            count += len(active)
            assert all(float(r[field+"_"+t]) == 0 for t in TERMS if t not in active)
        assert count == int(r["n_params"])
    scores = read("ude_scores")
    assert all(seeds[key(r)] == r["seed"] for r in scores)
    index = {(*key(r), r["model"]): r for r in scores}
    assert len(scores) == len(index) == 126*6
    for t in ("tight_error", "rk4_error"):
        errors = np.array([float(r[t]) for r in scores])
        assert np.max(errors) < 1e-4
        print(t, np.max(errors))
    reference = {(r["country"], r["sex"], r["model"]): float(r["log_rmse"])
                 for r in read("per_pop_metrics")}
    draws = np.random.default_rng(42).integers(21, size=(20000, 21))
    def interval(diff):
        boot = np.median(diff.reshape(21, 2)[draws], axis=(1, 2))
        return np.percentile(boot, [2.5, 97.5])

    summary = []
    for i in (1, 2, 3):
        def values(model, t):
            x = np.array([float(index[c, s, i, model][t]) for c, s in pairs])
            assert np.isfinite(x).all()
            return x
        for model in MODELS:
            errors = values(model, "log_rmse")
            if i == 1 and model in ("Neural", "Const"):
                label = "Wave-PDE-UDE" if model == "Neural" else "Wave-PDE-Const"
                ref = np.array([reference[c, s, label] for c, s in pairs])
                print(label, "maximum benchmark difference", np.max(abs(errors-ref)))
            diff = errors-values("Neural", "log_rmse")
            low, high = interval(diff)
            vs_const = errors-values("Const", "log_rmse")
            c_low, c_high = interval(vs_const)
            caps = values(model, "cap_count")
            summary.append(dict(start=i, model=model, log_rmse=np.median(errors),
                                e0_mae=values(model, "e0_mae").mean(),
                                a65_mape=values(model, "a65_mape").mean(),
                                path_rmse=np.median(values(model, "path_rmse")),
                                median_delta=np.median(diff), lower=low, upper=high,
                                wins=int(sum(diff < 0)), delta_const=np.median(vs_const),
                                lower_const=c_low, upper_const=c_high, wins_const=int(sum(vs_const < 0)),
                                capped_cells=int(caps.sum()),
                                capped_populations=int(sum(caps > 0))))
    save("ude_summary", summary)
    n = [int(r["n_params"]) for r in fits]
    print("refit size", min(n), np.median(n), max(n))


if __name__ == "__main__":
    main()
