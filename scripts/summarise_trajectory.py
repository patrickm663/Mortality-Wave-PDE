"""Audit selection from training losses alone and compare paired forecasts."""
from collections import defaultdict
import numpy as np
from summarise_fields import read, save
from summarise_ude import key, supports, support

RULES = ("Field", "Matched", "Free", "Full")


def pair(r):
    return int(r["v_terms"]), int(r["r_terms"])


def audit():
    scores = read("trajectory_scores")
    rows = {(*key(r), r["model"]): r for r in scores}
    assert len(rows) == len(scores) == 504
    grid = defaultdict(dict)
    seeds = {key(r): r["seed"] for r in read("ude_fits")}
    for r in read("trajectory_grid"):
        assert seeds[key(r)] == r["seed"] and pair(r) not in grid[key(r)]
        grid[key(r)][pair(r)] = float(r["train_rmse"])
    assert set(grid) == set(seeds) and len(grid) == 126
    selected = supports()
    old = {(*key(r), r["model"]): r for r in read("ude_scores")}
    for k, losses in grid.items():
        assert set(losses) == {(i, j) for i in range(1, 11) for j in range(1, 11)}
        assert np.isfinite(list(losses.values())).all()
        original = tuple(int(selected[k+(f,)]["terms"]) for f in ("v", "r"))
        def rank(p):
            return losses[p], sum(p), p[0]
        fixed = min((p for p in losses if sum(p) == sum(original)), key=rank)
        expected = (original, fixed, min(losses, key=rank), (10, 10))
        for rule, choice in zip(RULES, expected):
            row = rows[k+(rule,)]
            assert seeds[k] == row["seed"] and pair(row) == choice, (k, rule, choice, pair(row), losses[choice], losses[pair(row)])
            assert float(row["train_rmse"]) == losses[choice]
            assert int(row["n_params"]) == 3+sum(choice)
            assert max(abs(float(row[t])) for t in ("tight_error", "rk4_error")) < 1e-4
        for t in ("log_rmse", "path_rmse", "e0_mae", "a65_mape"):
            assert abs(float(rows[k+("Field",)][t])-float(old[k+("Both",)][t])) < 1e-9
    return rows, old, sorted({k[:2] for k in grid})


def main():
    rows, old, pops = audit()
    assert len(pops) == 42 and len({p[0] for p in pops}) == 21
    paths = {(*key(r), r["field"], int(r["terms"])): support(r) for r in read("ude_paths")}
    draws = np.random.default_rng(42).integers(21, size=(20000, 21))
    out = []
    for rule in RULES:
        def terms(p, i):
            v, r = pair(rows[(*p, i, rule)])
            return paths[(*p, i, "v", v)], paths[(*p, i, "r", r)]
        stable = sum(len({terms(p, i) for i in (1, 2, 3)}) == 1 for p in pops)
        for i in (1, 2, 3):
            def values(model, t):
                source = old if model in ("Neural", "Const") else rows
                a = np.array([float(source[(*p, i, model)][t]) for p in pops])
                assert np.isfinite(a).all()
                return a
            def measure(t):
                return values(rule, t)
            errors = measure("log_rmse")
            row = dict(start=i, model=rule, median_params=np.median(measure("n_params")),
                       stable_pairs=stable, changed=sum(pair(rows[(*p, i, rule)]) !=
                       pair(rows[(*p, i, "Field")]) for p in pops),
                       train_rmse=np.median(measure("train_rmse")), log_rmse=np.median(errors),
                       path_rmse=np.median(measure("path_rmse")), e0_mae=measure("e0_mae").mean(),
                       a65_mape=measure("a65_mape").mean(), capped_cells=int(sum(measure("cap_count"))))
            for model in ("Field", "Neural", "Const", "Full"):
                d = errors-values(model, "log_rmse")
                lo, hi = np.percentile(np.median(d.reshape(21, 2)[draws], axis=(1, 2)), [2.5, 97.5])
                for t, v in zip(("delta", "lo", "hi", "wins", "ties"),
                                (np.median(d), lo, hi, int(sum(d < 0)), int(sum(d == 0)))):
                    row[t+"_"+model.lower()] = v
            out.append(row)
    save("trajectory_summary", out)


if __name__ == "__main__":
    main()
