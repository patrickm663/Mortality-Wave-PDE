#!/usr/bin/env python3
"""Generate 6 publication-grade 300 DPI figures from canonical HMD multi-country CSVs."""

import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
PLOT_DIR = ROOT / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1D3557"
SLATE = "#457B9D"
TEAL = "#2A9D8F"
CRIMSON = "#C1121F"
AMBER = "#D98A00"
GREY = "#6C757D"
LIGHT_BG = "#F4F7FA"

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.edgecolor": "#BBBBBB",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 7.6,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#DDDDDD",
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "grid.color": "#E5E9EF",
    "grid.linewidth": 0.6,
})


def load_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def make_fig1() -> None:
    """Fig 1: (a) Full-lifespan 0-99 travelling wave (JPN F & USA M), (b) Synthetic twin v*(x)."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)

    # Panel (a): Read JPN Female & USA Male 1950, 1975, 2000, 2016
    ax = axes[0]
    jpn_f = {yr: np.zeros(100) for yr in (1950, 1975, 2000, 2016)}
    usa_m = {yr: np.zeros(100) for yr in (1950, 1975, 2000, 2016)}
    with (DATA_DIR / "hmd_21countries_0_99.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            yr = int(r["year"])
            if yr not in jpn_f:
                continue
            c, s, a, u = r["country"], r["sex"], int(r["age"]), float(r["u_log"])
            if c == "JPN" and s == "Female":
                jpn_f[yr][a] = u
            elif c == "USA" and s == "Male":
                usa_m[yr][a] = u

    ages = np.arange(100)
    cols = {1950: CRIMSON, 1975: AMBER, 2000: SLATE, 2016: TEAL}
    for yr in (1950, 1975, 2000, 2016):
        ax.plot(ages, jpn_f[yr], color=cols[yr], lw=1.7, ls="-", label=f"JPN F {yr}")
    ax.plot(ages, usa_m[1950], color=NAVY, lw=1.2, ls=":", alpha=0.65, label="USA M 1950")
    ax.plot(ages, usa_m[2016], color=NAVY, lw=1.5, ls="--", label="USA M 2016")
    ax.axvspan(0, 30, color=LIGHT_BG, zorder=0)
    ax.text(15, -0.55, "Infant sink\n& youth hump", ha="center", va="top", fontsize=7.2, color=GREY)
    ax.text(69, -0.55, "Adult Gompertz\ntravelling wave", ha="center", va="top", fontsize=7.2, color=NAVY)
    # Arrow and label sit in the clear band below the curves (all > -6 for ages >= 58)
    # and above the legend, so they do not overlap any series.
    ax.annotate("", xy=(78, -6.6), xytext=(62, -6.6),
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.5))
    ax.text(70, -6.85, r"$v > 0$", ha="center", va="top", fontsize=8.0, color=NAVY)
    ax.set_xlabel("Age $x$ (years)")
    ax.set_ylabel(r"Log central mortality rate $\ln m_{x,t}$")
    ax.set_title("(a) Full-Lifespan Mortality Dynamics (Ages 0–99)")
    ax.set_xlim(0, 99)
    ax.set_ylim(-10.5, 0.0)
    ax.grid(True)
    ax.legend(loc="lower right", ncol=2, fontsize=6.9)

    # Panel (b): Synthetic twin recovery of v*(x) across adult ages 40-99
    ax = axes[1]
    rows = load_csv(RES_DIR / "synthetic_recovery.csv")
    sindy_rows = load_csv(RES_DIR / "synthetic_sindy.csv")
    r2_u = float(sindy_rows[0]["v_r2"])
    r_u = float(sindy_rows[0]["v_corr"])
    r2_s = float(sindy_rows[0]["sindy_r2"])

    ag = np.array([int(r["age"]) for r in rows])
    vt = np.array([float(r["v_true"]) for r in rows])
    vc = np.array([float(r["v_const"]) for r in rows])
    vu = np.array([float(r["v_ude"]) for r in rows])
    vs = np.array([float(r["v_sindy"]) for r in rows])

    ax.plot(ag, vc, color=GREY, lw=1.5, ls=":", label=f"Wave-PDE-Const ($v_0={vc[0]:.2f}$)")
    ax.plot(ag, vt, color=NAVY, lw=3.0, alpha=0.35, label=r"True $v^*(x)$ (Gaussian peak)")
    ax.plot(ag, vu, color=TEAL, lw=2.0, label=f"Wave-PDE-AgeUDE ($R^2={r2_u:.2f},\\,r={r_u:.2f}$)")
    ax.plot(ag, vs, color=CRIMSON, lw=1.6, ls="--", label=f"STLSQ SINDy ($R^2={r2_s:.2f}$)")
    ax.set_xlabel("Adult age $x$ (years)")
    ax.set_ylabel("Wave speed $v(x)$ (yr postponed / yr)")
    ax.set_title("(b) Synthetic Twin Wave-Speed Recovery")
    ax.set_xlim(40, 99)
    ax.set_ylim(0.05, 0.43)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.3)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(PLOT_DIR / "fig1_lifespan_wave_and_synthetic.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2() -> None:
    """Fig 2: 2x2 country case studies of held-out life expectancy at birth e0(t)."""
    rows = load_csv(RES_DIR / "case_study_curves.csv")
    cases = [
        ("JPN", "Female", "Japan — Female (Longevity Leader)"),
        ("USA", "Male",   "United States — Male"),
        ("IRL", "Male",   "Ireland — Male"),
        ("BGR", "Male",   "Bulgaria — Male (Post-1990 Transition)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), dpi=300)

    styles = [
        ("LC-Full",         SLATE,   "--", 1.5),
        ("Li-Lee",          GREY,    ":",  1.5),
        ("MP-EmbedNet",     AMBER,   "-.", 1.8),
        ("LG-AutoRegNet",   CRIMSON, "--", 1.7),
        ("Wave-PDE-Global", TEAL,    "-",  2.2),
    ]

    for ax, (code, sex, title) in zip(axes.flat, cases):
        sub = [r for r in rows if r["country"] == code and r["sex"] == sex]
        # Observed timeline 1990..2016
        obs_hist = sorted(
            [(int(r["year"]), float(r["e0_obs"])) for r in sub if r["model"] == "Observed"],
            key=lambda z: z[0],
        )
        obs_test = sorted(
            [(int(r["year"]), float(r["e0_obs"])) for r in sub if r["model"] == "Wave-PDE-Global"],
            key=lambda z: z[0],
        )
        yrs_all = [z[0] for z in obs_hist] + [z[0] for z in obs_test]
        e0_all = [z[1] for z in obs_hist] + [z[1] for z in obs_test]

        ax.axvspan(2000.5, 2016.4, color=LIGHT_BG, zorder=0)
        ax.axvline(2000.5, color=GREY, lw=0.9, ls=":")
        ax.plot(yrs_all[:11], e0_all[:11], color=NAVY, lw=2.0, label="Observed (train)")
        ax.scatter(yrs_all[11:], e0_all[11:], color="white", edgecolors=NAVY, linewidths=1.3, s=22, zorder=5, label="Observed (test)")

        for mname, col, ls, lw in styles:
            m_pts = sorted(
                [(int(r["year"]), float(r["e0_pred"])) for r in sub if r["model"] == mname],
                key=lambda z: z[0],
            )
            ax.plot([z[0] for z in m_pts], [z[1] for z in m_pts], color=col, ls=ls, lw=lw, label=mname)

        ax.set_title(title, fontsize=9.8)
        ax.set_ylabel(r"Period $e_0(t)$ (years)")
        ax.set_xlim(1989.6, 2016.4)
        ax.set_xticks([1990, 1995, 2000, 2005, 2010, 2016])
        ax.grid(True)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.025),
               fontsize=7.9, frameon=True, edgecolor="#CCCCCC")
    fig.tight_layout(rect=[0, 0.04, 1, 1], h_pad=1.7, w_pad=1.8)
    fig.savefig(PLOT_DIR / "fig2_country_case_studies.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3() -> None:
    """Fig 3: 2x2 global wave speed profiles, SINDy fit, and 21-country alpha_c ranking."""
    gw = load_csv(RES_DIR / "global_wave_profiles.csv")
    cm = load_csv(RES_DIR / "country_wave_multipliers.csv")
    sindy = load_csv(RES_DIR / "sindy_wave_laws.csv")

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), dpi=300)

    # Top row: Female & Male adult wave-speed evolution (1960, 1980, 2000, 2016)
    for ax, sex in [(axes[0, 0], "Female"), (axes[0, 1], "Male")]:
        sub = [r for r in gw if r["sex"] == sex and int(r["age"]) >= 40]
        ag = np.array([int(r["age"]) for r in sub])
        ax.plot(ag, [float(r["v_1960"]) for r in sub], color=CRIMSON, lw=1.6, ls=":", label="1960")
        ax.plot(ag, [float(r["v_1980"]) for r in sub], color=AMBER, lw=1.8, ls="-.", label="1980")
        ax.plot(ag, [float(r["v_2000"]) for r in sub], color=NAVY, lw=2.2, label="2000 (end train)")
        ax.plot(ag, [float(r["v_2016"]) for r in sub], color=TEAL, lw=1.8, ls="--", label="2016 (extrap.)")
        ax.set_title(f"Global Wave Speed — {sex} ($v_{{\\mathrm{{glob}}}}(x,t)$)")
        ax.set_xlabel("Adult age $x$ (years)")
        ax.set_ylabel("Age postponed / yr")
        ax.set_xlim(40, 99)
        ax.grid(True)
        ax.legend(loc="upper right", fontsize=7.6)

    # Bottom left: 2000 wave speed vs STLSQ SINDy (Female & Male)
    ax = axes[1, 0]
    for sex, col in [("Female", CRIMSON), ("Male", SLATE)]:
        sub = [r for r in gw if r["sex"] == sex and int(r["age"]) >= 40]
        ag = np.array([int(r["age"]) for r in sub])
        v2k = np.array([float(r["v_2000"]) for r in sub])
        vs = np.array([float(r["v_sindy_2000"]) for r in sub])
        sr = next(r for r in sindy if r["sex"] == sex and r["candidate"] == "Full STLSQ")
        r2 = float(sr["r2"])
        ax.plot(ag, v2k, color=col, lw=2.3, alpha=0.45, label=f"{sex} UDE (2000)")
        ax.plot(ag, vs, color=col, lw=1.6, ls="--", label=f"{sex} STLSQ ($R^2={r2:.2f}$)")
    ax.set_title("Symbolic STLSQ Fit to Year-2000 Wave Speed")
    ax.set_xlabel("Adult age $x$ (years)")
    ax.set_ylabel("Age postponed / yr")
    ax.set_xlim(40, 99)
    ax.set_ylim(0.30, 0.72)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=7.4)

    # Bottom right: Ranked country multipliers alpha_c (Female vs Male)
    ax = axes[1, 1]
    codes = sorted(set(r["country"] for r in cm))
    af = {r["country"]: float(r["alpha_wave"]) for r in cm if r["sex"] == "Female"}
    am = {r["country"]: float(r["alpha_wave"]) for r in cm if r["sex"] == "Male"}
    codes_sorted = sorted(codes, key=lambda c: 0.5 * (af[c] + am[c]))
    y_pos = np.arange(len(codes_sorted))
    ax.axvline(1.0, color=GREY, lw=0.9, ls=":")
    ax.scatter([af[c] for c in codes_sorted], y_pos, color=CRIMSON, s=28, label="Female", zorder=4)
    ax.scatter([am[c] for c in codes_sorted], y_pos, color=NAVY, s=28, marker="s", label="Male", zorder=4)
    for yp, c in zip(y_pos, codes_sorted):
        ax.plot([af[c], am[c]], [yp, yp], color="#CCCCCC", lw=1.0, zorder=2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(codes_sorted, fontsize=7.1)
    ax.set_xlabel(r"Country wave-speed multiplier $\alpha_c$")
    ax.set_title(r"21-Country Longevity Multipliers ($\alpha_c$)")
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", fontsize=7.6)

    fig.tight_layout(h_pad=1.9, w_pad=2.1)
    fig.savefig(PLOT_DIR / "fig3_global_wave_and_multipliers.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4() -> None:
    """Fig 4: (a) holdout log-RMSE by model across 42 pops, (b) 42-pop profile likelihood v0_c."""
    overall = load_csv(RES_DIR / "summary_overall.csv")
    prof = load_csv(RES_DIR / "profile_identifiability.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=300)

    # Panel (a): Median log-RMSE with 95% bootstrap CI
    ax = axes[0]
    overall_s = sorted(overall, key=lambda r: float(r["med_log_rmse"]))
    y_pos = np.arange(len(overall_s))
    meds = np.array([float(r["med_log_rmse"]) for r in overall_s])
    lo_e = meds - np.array([float(r["ci_lo"]) for r in overall_s])
    hi_e = np.array([float(r["ci_hi"]) for r in overall_s]) - meds
    colors = []
    for r in overall_s:
        m = r["model"]
        if m == "Wave-PDE-Global":
            colors.append(TEAL)
        elif m in ("Wave-PDE-Const", "Wave-PDE-UDE"):
            colors.append(NAVY)
        elif m in ("MP-EmbedNet", "LG-AutoRegNet"):
            colors.append(AMBER)
        elif m == "BlackBox-MLP":
            colors.append(CRIMSON)
        else:
            colors.append(SLATE)

    bars = ax.barh(y_pos, meds, color=colors, height=0.64, alpha=0.9)
    for bar, r in zip(bars, overall_s):
        if r["model"].endswith("-JO"):  # jump-off variants of the factor models
            bar.set_hatch("////")
            bar.set_edgecolor("white")
    ax.errorbar(meds, y_pos, xerr=[lo_e, hi_e], fmt="none", ecolor="#222222", elinewidth=1.1, capsize=2.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r["model"] for r in overall_s], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlabel("Median holdout log-RMSE (2001–2016, ages 0–99)")
    ax.set_title(f"(a) {len(overall_s)}-Model Holdout Accuracy ($N = 42$ Populations)")
    ax.grid(True, axis="x")
    xmax = float(np.max(meds + hi_e))
    ax.set_xlim(0, xmax * 1.38)
    for yp, r, med, he in zip(y_pos, overall_s, meds, hi_e):
        ax.text(med + he + xmax * 0.025, yp, f"{med:.3f} (e0: {float(r['mean_e0_mae']):.2f}y)",
                va="center", ha="left", fontsize=6.9, color=NAVY)

    # Panel (b): 42-population 1D profile likelihood curves for v0_c
    ax = axes[1]
    by_pop: dict[tuple[str, str], list[dict]] = {}
    for r in prof:
        by_pop.setdefault((r["country"], r["sex"]), []).append(r)

    n_int = 0
    n_bnd = 0
    for key, recs in by_pop.items():
        recs_s = sorted(recs, key=lambda x: int(x["grid_idx"]))
        vs = np.array([float(r["v0_fixed"]) for r in recs_s])
        dl = np.array([float(r["delta_loss"]) for r in recs_s])
        cls = recs_s[0]["classification"]
        if cls == "interior_minimum":
            n_int += 1
            ax.plot(vs, dl, color=TEAL, alpha=0.45, lw=1.05)
        else:
            n_bnd += 1
            ax.plot(vs, dl, color=CRIMSON, alpha=0.65, lw=1.15)

    ax.set_yscale("symlog", linthresh=1e-4)
    ax.set_ylim(-2e-5, 0.05)
    ax.set_xlim(0.005, 0.505)
    ax.set_xlabel(r"Fixed adult wave speed $v_{0,c}$ (yr postponed / yr)")
    ax.set_ylabel(r"Profile loss increase $\Delta L(v_{0,c})$")
    ax.set_title("(b) 1D Profile-Likelihood Audit (All 42 Pops)")
    ax.grid(True)
    p_int = mpatches.Patch(color=TEAL, alpha=0.65, label=f"Interior min ({n_int}/42)")
    p_bnd = mpatches.Patch(color=CRIMSON, alpha=0.70, label=f"Boundary min ({n_bnd}/42)")
    ax.legend(handles=[p_int, p_bnd], loc="upper right", fontsize=7.8)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(PLOT_DIR / "fig4_benchmark_and_profiles.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


PURPLE = "#7B2CBF"
# Models drawn in the age-profile figure: (name, colour, linestyle, linewidth)
PROFILE_MODELS = [
    ("LC-Full", AMBER, "-", 1.1),
    ("Li-Lee", SLATE, "-", 1.1),
    ("BlackBox-MLP", GREY, "--", 1.1),
    ("MP-EmbedNet", CRIMSON, "--", 1.1),
    ("LG-AutoRegNet", PURPLE, "-.", 1.1),
    ("Wave-PDE-Global", TEAL, "-", 1.7),
]
PROFILE_POPS = [("JPN", "Female"), ("USA", "Male"), ("IRL", "Male"), ("BGR", "Male")]
PROFILE_YEARS = [2001, 2008, 2016]


def make_fig5() -> None:
    """Fig 5: forecast age profiles ln m_x by model, case-study populations x forecast years."""
    curves: dict = {}
    for r in load_csv(RES_DIR / "forecast_age_curves.csv"):
        yr = int(r["year"])
        if yr in PROFILE_YEARS:
            curves.setdefault((r["country"], r["sex"], yr, r["model"]), np.full(100, np.nan))[
                int(r["age"])] = float(r["u_log"])
    fig, axes = plt.subplots(len(PROFILE_POPS), len(PROFILE_YEARS), figsize=(10.5, 11.2),
                             dpi=300, sharex=True)
    ages = np.arange(100)
    for i, (code, sex) in enumerate(PROFILE_POPS):
        for j, yr in enumerate(PROFILE_YEARS):
            ax = axes[i, j]
            obs = curves[(code, sex, yr, "Observed")]
            ax.scatter(ages, obs, s=4.0, color="#222222", alpha=0.55, lw=0, zorder=1, label="Observed")
            for mname, col, ls, lw in PROFILE_MODELS:
                ax.plot(ages, curves[(code, sex, yr, mname)], color=col, ls=ls, lw=lw, zorder=2,
                        label=mname)
            h = yr - 2000
            ax.set_title(f"{code} {sex}, {yr} ($h={h}$)", fontsize=9.0)
            ax.grid(True)
            ax.set_xlim(0, 99)
            if j == 0:
                ax.set_ylabel(r"$\ln m_{x,t}$")
            if i == len(PROFILE_POPS) - 1:
                ax.set_xlabel("Age $x$ (years)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, fontsize=7.6,
               bbox_to_anchor=(0.5, -0.005), markerscale=2.5)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(PLOT_DIR / "fig5_forecast_age_profiles.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# Label nudges for points that sit close together in Fig 6(b)
LABEL_OFFSETS = {
    "Wave-PDE-Const": ((-5, 4), "right"),
    "Wave-PDE-UDE": ((5, -9), "left"),
    "Wave-PDE-Global": ((5, -3), "left"),
    "Li-Lee-JO": ((5, -10), "left"),
}


def make_fig6() -> None:
    """Fig 6: forecast roughness relative to observed, and the accuracy-smoothness trade-off."""
    sm = {r["model"]: r for r in load_csv(RES_DIR / "smoothness_summary.csv")}
    ov = {r["model"]: r for r in load_csv(RES_DIR / "summary_overall.csv")}
    models = [m for m in ov if m in sm]
    models.sort(key=lambda m: float(sm[m]["med_ratio_rough_age"]))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4), dpi=300,
                                   gridspec_kw={"width_ratios": [1.15, 1.0]})
    # (a) dot plot: median per-population roughness ratio vs observed (log scale)
    y = np.arange(len(models))
    for key, col, mk, lab in [("med_ratio_rough_age_2_39", AMBER, "o", "Age, 2–39"),
                              ("med_ratio_rough_age_40_99", NAVY, "s", "Age, 40–99"),
                              ("med_ratio_rough_age_h1", SLATE, "D", "Age 2–99, $h=1$"),
                              ("med_ratio_rough_age_h16", CRIMSON, "v", "Age 2–99, $h=16$")]:
        vals = np.array([float(sm[m][key]) for m in models])
        vals = np.where(vals > 0, vals, np.nan)
        ax1.scatter(vals, y, color=col, marker=mk, s=26, zorder=3, label=lab)
    ax1.axvline(1.0, color=GREY, lw=1.0, ls="--", zorder=1)
    ax1.set_xscale("log")
    ax1.set_yticks(y)
    ax1.set_yticklabels(models, fontsize=8.0)
    ax1.set_xlabel("Roughness relative to observed data (median over 42 populations; dashed line = 1)")
    ax1.set_title("(a) Forecast Roughness by Model")
    ax1.grid(True, axis="x")
    ax1.legend(loc="lower right", fontsize=7.2)
    # (b) accuracy vs age roughness
    for m in models:
        xv = float(sm[m]["med_ratio_rough_age"])
        yv = float(ov[m]["med_log_rmse"])
        col = TEAL if m.startswith("Wave-PDE") else (CRIMSON if m in ("MP-EmbedNet", "LG-AutoRegNet", "BlackBox-MLP") else SLATE)
        ax2.scatter(xv, yv, color=col, s=30, zorder=3)
        offset, ha = LABEL_OFFSETS.get(m, ((4, 3), "left"))
        ax2.annotate(m, (xv, yv), xytext=offset, textcoords="offset points", fontsize=6.8,
                     color="#333333", ha=ha)
    ax2.set_xscale("log")
    ax2.set_xlabel("Age roughness relative to observed (median)")
    ax2.set_ylabel("Median holdout log-RMSE")
    ax2.set_title("(b) Accuracy versus Age-Profile Smoothness")
    ax2.grid(True)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "fig6_forecast_smoothness.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("FIGURES_OK")
    for p in sorted(PLOT_DIR.glob("*.png")):
        print(f"  {p.name}: {p.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
