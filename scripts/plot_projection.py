"""Plot median paths and individual country ranges for the 2016-origin projection."""
import csv
from pathlib import Path
import numpy as np
from make_figures import plt, RES_DIR, PLOT_DIR, TEAL, NAVY, AMBER

ROOT = Path(__file__).resolve().parents[1]
years = np.arange(2016, 2051)
sexes = ["Female", "Male"]
models = ["Global", "Li-Lee"]


def load_paths():
    with (RES_DIR/"projection_2050.csv").open() as f:
        raw = list(csv.DictReader(f))
    paths = {(r["model"], r["sex"], r["country"], int(r["year"])): r for r in raw}
    countries = sorted({key[2] for key in paths})
    assert len(countries) == 21 and len(paths) == len(raw) == 2940
    def series(model, sex, field):
        a = np.array([[float(paths[model,sex,c,y][field]) for y in years] for c in countries])
        assert np.isfinite(a).all()
        return a
    with (RES_DIR/"projection_age_rates.csv").open() as f:
        rates = {(r["model"],r["sex"],r["country"],int(r["year"])):
                 np.array([float(r[f"m{x}"]) for x in range(100)]) for r in csv.DictReader(f)}
    assert len(rates) == 252
    observed = {(s,c):np.full(100, np.nan) for s in sexes for c in countries}
    with (ROOT/"data/hmd_21countries_0_99.csv").open() as f:
        for r in csv.DictReader(f):
            if r["year"] == "2016":
                observed[r["sex"],r["country"]][int(r["age"])] = float(r["mx_floored"])
    for model in models:
        for (sex,c), a in observed.items():
            rates[model,sex,c,2016] = a
        for c in countries:
            for year in (2016,2030,2040,2050):
                f,m = [rates[model,s,c,year] for s in sexes]
                assert np.all(np.isfinite([f,m])) and min(f.min(),m.min()) > 0
                assert sum(m[40:] < f[40:]) == int(paths[model,"Male",c,year]["male_below_female_40_99"])
    return countries, series, rates


def summarise(countries, series, rates):
    with (RES_DIR/"projection_summary.csv").open("w") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["model","sex","year","median_e0","min_e0","max_e0","median_a65","median_change_e0",
                    "declines","adult_inversions","male_below_female_ages","male_higher_e0","countries_crossing",
                    "infant_per_1000","min_rate","max_rate","median_65_per_1000"])
        for model in models:
            crosses = series(model,"Male","male_below_female_40_99")
            gap = series(model,"Female","e0")-series(model,"Male","e0")
            assert np.array_equal(crosses, series(model,"Female","male_below_female_40_99"))
            for s in sexes:
                e, a = series(model,s,"e0"), series(model,s,"a65")
                inv = series(model,s,"inversions")
                if model == "Global":
                    assert np.array_equal(e[:,0],series("Li-Lee",s,"e0")[:,0])
                for y in (2016,2030,2040,2050):
                    i = y-2016
                    d = e[:,i]-e[:,0]
                    mx = np.stack([rates[model,s,c,y] for c in countries])
                    assert np.allclose(mx.min(axis=1),series(model,s,"min_rate")[:,i],rtol=1e-7)
                    assert np.allclose(mx.max(axis=1),series(model,s,"max_rate")[:,i],rtol=1e-7)
                    assert (np.diff(mx[:,40:],axis=1)<0).sum() == inv[:,i].sum()
                    w.writerow([model,s,y,np.median(e[:,i]),e[:,i].min(),e[:,i].max(),np.median(a[:,i]),
                                np.median(d),sum(d<0),int(inv[:,i].sum()),int(crosses[:,i].sum()),
                                sum(gap[:,i]<0),sum(crosses[:,i]>0),1000*np.median(mx[:,0]),mx.min(),
                                mx.max(),1000*np.median(mx[:,65])])
                print(model,s,"declines", [c for c,d in zip(countries,e[:,-1]-e[:,0]) if d<0],
                      "male higher e0",[c for c,d in zip(countries,gap[:,-1]) if d<0])


def plot(countries, series, rates):
    fig,axes = plt.subplots(2,2,figsize=(10,6.3),sharey="row")
    with (RES_DIR/"projection_history.csv").open() as f:
        history = {(r["sex"],r["country"],int(r["year"])):float(r["e0"]) for r in csv.DictReader(f)}
    for col,s in enumerate(sexes):
        ax, lower = axes[:,col]
        e = series("Global",s,"e0")
        past = np.arange(1982,2017)
        hist = np.array([[history[s,c,y] for y in past] for c in countries])
        assert np.array_equal(hist[:,-1], e[:,0])
        print(s, "historical median gain", np.median(hist[:,-1]-hist[:,0]))
        ax.plot(past,np.median(hist,axis=0),color=AMBER,lw=2,label="Observed")
        ax.axvline(2016,color="#999999",ls=":",lw=1)
        ax.fill_between(years,e.min(axis=0),e.max(axis=0),color=TEAL,alpha=0.15,label="PDE country range")
        for model, colour, ls in zip(models,[TEAL,NAVY],["-","--"]):
            ax.plot(years,np.median(series(model,s,"e0"),axis=0),color=colour,ls=ls,lw=2,
                    label="Pooled PDE" if model=="Global" else "Li–Lee")
        ax.set_title(f"{s}   |   Period life expectancy")
        ax.set_xticks([1982,2000,2016,2030,2050])
        ax.set_xlim(1982,2050)
        lower.set_title(f"{s}   |   Age-specific central rates")
        for model,year,colour,ls,label in [("Global",2016,AMBER,":","2016 observed"),
                                           ("Global",2050,TEAL,"-","2050 pooled PDE"),
                                           ("Li-Lee",2050,NAVY,"--","2050 Li–Lee")]:
            y = np.median([rates[model,s,c,year] for c in countries],axis=0)
            lower.semilogy(range(100),y,color=colour,ls=ls,lw=2,label=label)
        lower.set_xlabel("Age (years)")
        lower.set_xlim(0,99)
        for a in (ax,lower):
            a.grid(axis="y")
            a.set_axisbelow(True)
        if col == 0:
            ax.set_ylabel("Years at birth")
            lower.set_ylabel("Central death rate (log scale)")
            ax.legend(loc="lower right")
            lower.legend(loc="upper left")
    fig.tight_layout(pad=1.3)
    fig.savefig(PLOT_DIR/"fig7_projection_2050.png",dpi=260)
    plt.close(fig)


if __name__ == "__main__":
    data = load_paths()
    summarise(*data)
    plot(*data)
