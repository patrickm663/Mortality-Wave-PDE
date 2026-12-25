"""Audit shared-field refits and compare matched out-of-sample paths."""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT/"results"
STARTS = ((42,142), (10037,10038), (10074,10075))


def read(name):
    with (RES/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (RES/(name+".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def profiles():
    rows = read("conditional_profiles")
    assert len(rows) == 42*26
    summary, surfaces = [], {}
    for c,s in sorted({(r["country"],r["sex"]) for r in rows}):
        subset = [r for r in rows if (r["country"],r["sex"]) == (c,s)]
        assert len(subset) == 26
        alpha, loss, drift = [np.array([float(r[k]) for r in subset]) for k in ("alpha","loss","drift")]
        assert np.all(np.diff(alpha)>0)
        r = np.arange(-100,101,5)
        z = np.array([[float(row[f"r{i}"]) for i in r] for row in subset])
        assert np.isfinite(z).all() and np.all(z.min(axis=1) >= loss-1e-10)
        idx = np.argmin(loss)
        close = loss <= loss.min()*1.01
        summary.append(dict(country=c, sex=s, alpha=alpha[idx], drift=drift[idx],
                            near_span=np.ptp(alpha[close]), lower=int(idx==0), upper=int(idx==25),
                            monotone=int(np.all(np.diff(loss)>=0) or np.all(np.diff(loss)<=0)),
                            clipped_span=int(close[0] or close[-1]),
                            zero_cost_pct=100*(z[:,20].min()/loss.min()-1)))
        surfaces[c,s] = alpha, r/1000, 100*(z/loss.min()-1), drift
    assert len(summary) == 42
    save("conditional_summary",summary)
    for k in ("lower","upper","monotone","clipped_span","near_span","zero_cost_pct"):
        a = [r[k] for r in summary]
        print(k, "median", np.median(a), "sum", sum(a))
    return surfaces


def scores():
    rows = read("field_scores")
    ref = {(r["country"],r["sex"],r["seed"]):float(r["log_rmse"]) for r in read("multistart_per_pop")}
    assert len(rows) == 504
    wider = read("drift_sensitivity")
    assert len(wider) == 126
    for r in wider:
        r["model"] = "Extended"
    rows.extend(wider)
    out = []
    draw = np.random.default_rng(42).integers(21,size=(20000,21))
    for i, seeds in enumerate(STARTS):
        group = [r for r in rows if int(r["seed"]) in seeds]
        def values(model, key):
            sub = sorted((r for r in group if r["model"] == model),key=lambda r:(r["country"],r["sex"]))
            assert len({(r["country"],r["sex"]) for r in sub}) == len(sub) == 42
            a = np.array([float(r[key]) for r in sub])
            assert np.isfinite(a).all()
            return a
        for row in group:
            if row["model"] == "Original":
                expected = ref[row["country"],row["sex"],row["seed"]]
                assert abs(float(row["log_rmse"])-expected) < 1e-6
        for model in ("Original","Neural","Zero-drift","Extended","Quadratic"):
            if model == "Extended":
                assert np.all(values(model,"loss") <= values("Zero-drift","loss")+1e-10)
            error = values(model,"log_rmse")
            diff = error-values("Neural","log_rmse")
            low, high = np.percentile(np.median(diff.reshape(21,2)[draw],axis=(1,2)),[2.5,97.5])
            out.append(dict(start=i+1,model=model,log_rmse=np.median(error),
                            e0_mae=values(model,"e0_mae").mean(), a65_mape=values(model,"a65_mape").mean(),
                            median_delta=np.median(diff),lower=low,upper=high,wins=int(sum(diff<0)),
                            median_path_change="" if model=="Extended" else np.median(values(model,"path_rmse")),
                            at_upper=int(sum(values(model,"alpha")== (10. if model=="Extended" else 2.5))),
                            min_beta=values(model,"beta").min(),max_alpha=values(model,"alpha").max()))
    save("field_summary",out)


def plot(surfaces):
    from make_figures import plt, PLOT_DIR, AMBER
    fig, axes = plt.subplots(1,2,figsize=(9.6,3.8),sharey=True,layout="constrained")
    for ax, key in zip(axes,[("JPN","Female"),("FIN","Male")]):
        a,r,z,d = surfaces[key]
        mesh = ax.contourf(a,r,z.T,levels=[0,.1,.25,.5,1,2,5,10,25,50],cmap="Blues",extend="max")
        ax.plot(a,d,c=AMBER,lw=2,label="Best drift at each multiplier")
        ax.axhline(0,color="0.35",ls=":",lw=1)
        ax.set_title("Japan, female" if key[0]=="JPN" else "Finland, male")
        ax.set_xlabel("Transport multiplier")
        ax.set_ylim(-.10,.10)
    axes[0].set_ylabel("Background drift per year")
    axes[0].legend(loc="lower left")
    fig.colorbar(mesh,ax=axes,label="Loss increase (%)")
    fig.savefig(PLOT_DIR/"fig8_conditional_profiles.png",dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    scores()
    plot(profiles())
