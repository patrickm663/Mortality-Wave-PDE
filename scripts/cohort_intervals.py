"""Backtest paired-sex empirical bands for observed 15-year cohort values."""
import csv
import math
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"
SEXES = ("Female", "Male")
MODELS = ("Global", "Li-Lee", "Global-WH", "Li-Lee-WH", "Adult-shift", "Naive")


def score(rows, origin, model):
    subset = [r for r in rows if int(r["origin"]) == origin and r["model"] == model]
    values = {(r["country"], r["sex"]): (float(r["predicted_temp"]), float(r["observed_temp"]))
              for r in subset}
    countries = sorted({country for country, _ in values})
    assert len(values) == len(subset) == 42 and len(countries) == 21
    assert all(math.isfinite(x) and x > 0 for pair in values.values() for x in pair)
    return {c: [values[c, sex] for sex in SEXES] for c in countries}


def evaluate(rows, model, origin, target):
    # At issuance the last fully observed cohort was issued 15 years earlier.
    calibration = score(rows, origin-15, model)
    test = score(rows, origin, model)
    assert calibration.keys() == test.keys()
    errors = sorted(max(abs(math.log(y/p)) for p,y in pair) for pair in calibration.values())
    rank = math.ceil((len(errors)+1)*target)
    radius = errors[rank-1]
    details = []
    covered = 0
    for country, pair in test.items():
        hits = []
        for sex, (p,y) in zip(SEXES, pair):
            lower, upper = p*math.exp(-radius), p*math.exp(radius)
            hits.append(lower <= y <= upper)
            details.append(dict(model=model, origin=origin, target=target, country=country, sex=sex,
                                predicted=p, observed=y, lower=lower, upper=upper, hit=int(hits[-1])))
        covered += all(hits)
    summary = dict(model=model, calibration=origin-15, origin=origin, target=target,
                   rank=rank, radius=radius, width_pct=200*math.sinh(radius),
                   paired_hits=covered, marginal_hits=sum(r["hit"] for r in details))
    return summary, details


def main():
    with (RES/"revision_per_pop.csv").open() as f:
        rows = list(csv.DictReader(f))
    summaries, intervals = [], []
    for model in MODELS:
        for origin in (1995, 2000):
            for target in (0.8, 0.9):
                summary, detail = evaluate(rows, model, origin, target)
                summaries.append(summary)
                intervals.extend(detail)
            assert summaries[-1]["width_pct"] >= summaries[-2]["width_pct"]
            assert summaries[-1]["paired_hits"] >= summaries[-2]["paired_hits"]
    for name, records in [("cohort_bands",intervals), ("cohort_coverage",summaries)]:
        with (RES/f"{name}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
