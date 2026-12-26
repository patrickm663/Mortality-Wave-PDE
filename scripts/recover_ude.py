"""Compare explicit corrections directly with the frozen UDE, using no post-2000 observations."""
import csv
import numpy as np
from check_gompertz import ROOT, fields, integrate, key, network, read, save, symbolic


def rmse(delta):
    return np.sqrt(np.mean(delta**2))


def output_errors(row, eqs, cubic):
    train = np.tanh((np.arange(201)[:, None]/4-30)/18)
    future = np.tanh((np.arange(51, 67)[:, None]-30)/18)
    errors = {}
    for period, times in (("train", train), ("future", future)):
        for k, y, estimate in zip("vr", network(row, times), symbolic(row, eqs, times)):
            error = rmse(y-estimate)
            errors[f"sr_{k}_{period}"] = error
            errors[f"cubic_{k}_{period}"] = float(cubic[key(row), k][period+"_rmse"])
            if period == "train":
                r2 = 1-error**2/np.var(y)
                assert abs(r2-float(eqs[key(row), k]["r2"])) < 1e-8
                errors[f"sr_{k}_r2"] = r2
                errors[f"cubic_{k}_r2"] = float(cubic[key(row), k]["r2"])
    return errors


def compare(rows, anchors, eqs, cubic, paths):
    initial = np.stack([anchors[key(row)[1:]] for row in rows])
    d = .5/(1+np.exp(-np.array([float(r["D_raw"]) for r in rows])[:, None]))
    def rates(model):
        return list(map(np.stack, zip(*(fields(row, eqs, model) for row in rows))))
    v, r = rates("Neural")
    vs, rs = rates("SR")
    reference = integrate(initial, v, r, d, False, 16)
    results = []
    for row in rows:
        start, sex, country = key(row)
        results.append(dict(start=start, sex=sex, country=country, **output_errors(row, eqs, cubic)))
    for model, speed, reaction in (("Velocity", vs, r), ("Reaction", v, rs), ("Both", vs, rs)):
        pred = integrate(initial, speed, reaction, d, False, 16)
        coarse = integrate(initial, speed[:, ::2], reaction[:, ::2], d, False, 8)
        delta = np.max(abs(pred-coarse), axis=(1, 2))
        assert np.isfinite(pred).all() and delta.max() < 1e-4
        for i, row in enumerate(rows):
            results[i]["sr_"+model] = rmse(pred[i]-reference[i])
            results[i]["cubic_"+model] = float(paths[key(row), model]["path_rmse"])
            results[i]["step_error_"+model] = delta[i]
    return results


def main():
    anchors = {}
    with (ROOT/"data/hmd_21countries_0_99.csv").open() as f:
        for row in csv.DictReader(f):
            if row["year"] == "2000":
                pair = row["sex"], row["country"]
                if pair not in anchors:
                    anchors[pair] = np.full(100, np.nan)
                anchors[pair][int(row["age"])] = float(row["u_log"])
    eqs = {(key(r), r["field"]): r for r in read("sr_equations")}
    cubic = {(key(r), r["field"]): r for r in read("ude_paths") if r["selected"] == "1"}
    paths = {(key(r), r["model"]): r for r in read("ude_scores")}
    fits = read("ude_fits")
    assert len(eqs) == len(cubic) == 2*len(set(map(key, fits))) == 252
    out = [r for i in range(0, len(fits), 14)
           for r in compare(fits[i:i+14], anchors, eqs, cubic, paths)]
    save("ude_recovery", out)
    measures = list(out[0])[3:]
    save("ude_recovery_summary", [
        dict(start=start, **{m: np.median([r[m] for r in out if start in ("all", r["start"])])
                             for m in measures}) for start in ("all", 1, 2, 3)])


if __name__ == "__main__":
    main()
