# Full-Lifespan Human Mortality as a Travelling-Wave Advection–Diffusion–Reaction PDE

[![CI](https://github.com/patrickm663/Mortality-Wave-PDE/actions/workflows/ci.yml/badge.svg)](https://github.com/patrickm663/Mortality-Wave-PDE/actions/workflows/ci.yml)

> **Research disclosure.** The initial manuscript and implementation were developed using Antigravity (AGY) under Patrick Moehrke’s direction. OpenAI Codex assisted with the subsequent review, numerical checks, additional experiments and revision.

## Overview

Classical actuarial mortality models (Lee–Carter, Li–Lee) and multi-population neural networks forecast log central mortality rates without explicitly encoding the transport coupling temporal decline ($\partial_t \ln m$) to the local age slope of senescence ($\partial_x \ln m$). This study formulates full-lifespan human mortality across ages $0$–$99$ as a one-dimensional advection–diffusion–reaction (ADR) partial differential equation solved via the Method of Lines in a Universal Differential Equation (UDE) framework:

$$\frac{\mathrm{d}u_j}{\mathrm{d}t} = -w_{\mathrm{adult}}(x_j)\,v_\theta(x_j, t)\,\mathcal{D}_x^- u_j + w_D(x_j)\,D\,\mathcal{D}_{xx} u_j - r_\phi(x_j, t),$$

where $u(x,t) = \ln m(x,t)$, $w_{\mathrm{adult}}(x) = \mathrm{sigmoid}((x-30)/6)$, and $w_D(x) = \mathrm{sigmoid}((x-5)/2)$. In `Wave-PDE-Global`, one shared 20-parameter neural field $(v_{\mathrm{glob}}, r_{\mathrm{glob}})$ is pooled across 21 selected Human Mortality Database (HMD) countries per sex (42 sex–country populations, 281,400 total cells), while each country adapts through four scalars ($\alpha_c, \beta_c, D_c, r_{\infty,c}$)—104 fitted scalars per sex, or 4.95 per population.

Trained strictly on **1950–2000** (214,200 cells) and evaluated on **2001–2016** (67,200 cells), the PDE family is benchmarked against classical single- and multi-population baselines (`Naive-Last`, `LC-Full`, `LC-Recent`, `Li-Lee`, `BlackBox-MLP`) and two controlled, gradient-verified adaptations of the Richman–Wüthrich–Perla–Scognamiglio multi-population deep-learning literature (`MP-EmbedNet` and `LG-AutoRegNet`).

## Headline Out-of-Sample Results (`2001–2016`, 42 Populations)

The [overall summary](results/summary_overall.csv) reports 95% percentile intervals from 20,000 country resamples, retaining both sexes. The evaluation is retrospective because the forecast period informed development. The [paired country bootstrap](results/cluster_pairs.csv) is the primary comparison. Population-level tests below are supplementary and assume independence within countries.

| Model | Approx. $p$/pop | Med. log-RMSE [95% Boot. CI] | Mean log-RMSE | Mean $\mathrm{RW}_{10^4}$ | $e_0$ MAE (Bias) | $a_{65}$ MAPE (Bias) | Adult Inv. (/39,648) |
| :--- | ---: | :---: | ---: | ---: | :---: | :---: | ---: |
| `Wave-PDE-Global` | 5.0 | **0.2513** [0.2272, 0.3391] | 0.2912 | 2.70 | 0.68 (**-0.14**) | **2.41%** (-0.69%) | 24 |
| `Wave-PDE-UDE` | 25.0 | 0.2589 [0.2093, 0.3492] | 0.2945 | 3.10 | **0.67** (-0.25) | 2.42% (-1.29%) | 52 |
| `Wave-PDE-Const` | 5.0 | 0.2604 [0.2166, 0.3364] | **0.2894** | **1.88** | 0.78 (-0.60) | 3.04% (-2.72%) | 49 |
| `Li-Lee` | 211.6 | 0.2672 [0.2428, 0.3718] | 0.3056 | 2.39 | 1.29 (-1.06) | 4.72% (-4.20%) | 478 |
| `LG-AutoRegNet` | 13.0 | 0.2754 [0.2252, 0.3764] | 0.3289 | 2.66 | 1.23 (-1.22) | 5.72% (-5.72%) | 2,008 |
| `Li-Lee-JO` | 211.6 | 0.2883 [0.2236, 0.3823] | 0.3185 | 3.17 | 0.85 (-0.76) | 3.10% (-2.95%) | 3,305 |
| `LC-Full-JO` | 202.0 | 0.2942 [0.2452, 0.4233] | 0.3432 | 3.22 | 0.95 (-0.85) | 3.32% (-3.11%) | 3,723 |
| `LC-Recent` | 202.0 | 0.2977 [0.2419, 0.4184] | 0.3420 | 3.34 | 1.04 (-0.87) | 3.35% (-2.92%) | 1,669 |
| `LC-Full` | 202.0 | 0.3100 [0.2421, 0.3900] | 0.3348 | 70.75 | 1.51 (-1.37) | 5.65% (-5.27%) | 1,121 |
| `LC-Recent-JO` | 202.0 | 0.3225 [0.2506, 0.4111] | 0.3537 | 3.13 | 0.81 (-0.67) | 2.65% (-2.27%) | 4,050 |
| `MP-EmbedNet` | 23.5 | 0.3389 [0.3021, 0.4320] | 0.3777 | 10.03 | 0.96 (-0.21) | 2.78% (**-0.47%**) | 0 |
| `Naive-Last` | 0.0 | 0.3686 [0.3308, 0.4468] | 0.4061 | 2.79 | 1.99 (-1.99) | 5.91% (-5.90%) | 3,376 |
| `BlackBox-MLP` | 33.0 | 0.3974 [0.3457, 0.4580] | 0.4179 | 2.45 | 1.75 (-1.73) | 6.11% (-6.09%) | 0 |

The `-JO` rows are jump-off variants (Lee & Miller, 2001) of the factor models: they start from the observed year-2000 curve, as the PDEs do, and add each model's projected change. Anchoring alone does not close the gap: `Wave-PDE-Global` still beats `LC-Full-JO`, `LC-Recent-JO` and `Li-Lee-JO` on 41, 40 and 35 of 42 populations (Holm-adjusted Wilcoxon $p \le 9.1 \times 10^{-6}$). Jump-off anchoring removes `LC-Full`'s old-age raw-rate blow-up (70.75 → 3.22) but makes `LC-Recent` and `Li-Lee` worse, because the raw 2000 curve's sampling noise is carried through all 16 years (3,305–4,050 adult inversions).

### Additional experiments

The [spatial check](results/spatial_check.csv) compares upwind and centred advection at three grid spacings with fixed constant-model parameters. In [pooled refits](results/revision_summary.csv), removing explicit diffusion raises median log-RMSE from 0.2513 to 0.2768 but slightly lowers period annuity MAPE. Upwinding itself smooths the age profile. The [raw-rate influence check](results/rate_influence.csv) shows that Finland Male contributes 91.5% of LC-Full squared error.

The same summary covers five overlapping forecast origins and temporary cohort annuities. Against standard Li-Lee, the pooled PDE had lower median log-RMSE twice and lower temporary annuity MAPE at all five origins. With common smoothed anchors, Li-Lee had lower cohort error in 1980. The [2050 figure](plots/fig7_projection_2050.png) and [annual country paths](results/projection_2050.csv) use separate fits through 2016. The range across countries is descriptive and excludes uncertainty about future shocks.

### Replacing both population-specific UDE corrections

The [six-way comparison](results/ude_summary.csv) uses 42 populations with three starts each. The polynomial replacements are integrated in the PDE over 2001–2016. Each start uses the same historical observations. The table reports median log-RMSE across populations.

| Specification | Start 1 | Start 2 | Start 3 |
|---|---:|---:|---:|
| Neural UDE | 0.2589 | 0.2590 | 0.2604 |
| Replace velocity | 0.2569 | 0.2597 | 0.2671 |
| Replace reaction | 0.2677 | 0.2721 | 0.2706 |
| Replace both | 0.2676 | 0.2722 | 0.2768 |
| Refit selected terms from scratch | 0.2847 | 0.2674 | 0.2830 |
| Mechanistic PDE | 0.2604 | 0.2604 | 0.2604 |

The [polynomials](results/ude_paths.csv) fitted the neural residuals closely on the training grid. Joint substitution worsened median forecast error at all three starts. The [independent refits](results/ude_refits.csv) used a median of 14 parameters and trailed the five-parameter mechanistic model at every start. Only five populations retained the same sets of terms for both outputs across all starts. See the [term selection figure](plots/fig9_ude_terms.png), [stability counts](results/ude_stability.csv) and [individual scores](results/ude_scores.csv). The comparison is retrospective and specific to the polynomial library and selection rule.

### Selecting symbolic equations by trajectory error

For each fitted UDE we [scored all 100 pairs](results/trajectory_grid.csv) of training-derived velocity and reaction polynomials against observed log mortality in five ten-year windows ending by 2000. One search held the original total term count fixed. A second allowed every pair. Both reused each candidate's coefficients to isolate selection. The [forecast comparison](results/trajectory_summary.csv) covers 2001–2016.

| Median log-RMSE | Start 1 | Start 2 | Start 3 |
|---|---:|---:|---:|
| Original field selection | 0.26759 | 0.27216 | 0.27676 |
| Trajectory selection at matched size | 0.26635 | 0.27556 | 0.27211 |
| Unrestricted trajectory selection | 0.26902 | 0.27170 | 0.26131 |
| Full cubic library | 0.27039 | 0.26877 | 0.26834 |

Training error fell at all three starts. Every paired country bootstrap interval comparing either search with field selection included zero. The apparent gain at start 3 under unrestricted selection involved 19 improved forecasts, 18 worse forecasts and five ties. The [individual forecasts](results/trajectory_scores.csv) identify each equation pair by start, sex, country, seed and term counts. Join those identifiers to the corresponding velocity and reaction rows of [the polynomial paths](results/ude_paths.csv) to recover the coefficients. The design is retrospective.

### Temporary cohort annuity bands

The [coverage backtest](results/cohort_coverage.csv) uses the most recent fully observed 15-year cohort at each eligible origin. For each country the score is the larger absolute log error across sexes. A pair is covered only when both realised values fall within their respective bands. The pooled PDE’s 90% target covered 21 of 21 pairs at the 1995 origin and 13 of 21 at the 2000 origin. The band width fell from 16.45% to 3.26% of the forecast. The two evaluations overlap and do not establish future coverage. [Individual intervals](results/cohort_bands.csv) are available for six forecasting rules.

### Projection through 2050

![Historical and projected median period life expectancy and age profiles](plots/fig7_projection_2050.png)

The PDE projects 2050 median period life expectancy of 89.6 years for women and 87.3 for men, compared with 88.0 and 84.0 under Li-Lee. The projected gains are similar to the preceding 34 years of observed gains. The age-specific paths deserve caution. Median age-zero rates fall by about 90%, and male rates fall below female rates in 45 of 1,260 adult country–age cells. This historical scenario uses no observations beyond 2016. See the [summary](results/projection_summary.csv) and [age-specific projections](results/projection_age_rates.csv).

### Validation-Split Tuning

The PDE settings (regularisation, gating masks, wave-speed prior, optimiser budgets) were chosen during development that could see the 2001–2016 holdout, so they were re-selected without it: fit on 1950–1990, forecast 1991–2000 from the observed 1990 curve, vary each setting one at a time, and keep the configuration with the lowest median validation log-RMSE ([`results/validation_grid.csv`](results/validation_grid.csv)).

- **Low sensitivity:** every single-setting change moves `Wave-PDE-Global`'s median validation error by at most 4.2%; `Wave-PDE-Const` moves even less. Combining the per-setting winners did not help.
- **Selected:** twice the optimiser iterations for `Wave-PDE-Global`, and an adult-mask width of 4 for `Wave-PDE-Const`.
- **Holdout:** the validated `Wave-PDE-Global` has median log-RMSE 0.2553 [0.2173, 0.3349] (default 0.2513), but beats the default on 28/42 populations (Holm-adjusted Wilcoxon $p = 0.031$) and cuts $e_0$ MAE from 0.68 to 0.54 years and $a_{65}$ MAPE from 2.41% to 2.04%. Reselection checks sensitivity within the original design. It cannot erase the influence of earlier development on the evaluation period.

### Smoothed Forecast Anchors

Every anchored model inherits its starting curve's sampling noise, so nine smoothed starting curves were compared (three-year average, Whittaker–Henderson age smoothing at four strengths, and both combined; zero-death cells get zero weight and ages 0–1 are left alone). Each model's anchor was chosen on the 1991–2000 validation split and then applied once to 2001–2016 ([`results/anchor_summary.csv`](results/anchor_summary.csv), per population in [`results/anchor_per_pop.csv`](results/anchor_per_pop.csv)). Each cell shows raw → selected:

| Model | Selected anchor | Med. log-RMSE | $e_0$ MAE (yr) | Adult inv. | $h=1$ roughness vs observed |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Wave-PDE-Global` | `avg3_wh1` | 0.2513 → 0.2563 | 0.68 → 0.77 | 24 → 1 | 28.3% → 0.6% |
| `Wave-PDE-UDE` | `avg3_wh1` | 0.2589 → 0.2600 | 0.67 → 0.76 | 52 → 3 | 30.7% → 0.5% |
| `Wave-PDE-Const` | `avg3_wh1` | 0.2604 → 0.2572 | 0.78 → 0.94 | 49 → 6 | 32.8% → 0.6% |
| `Li-Lee-JO` | `avg3_wh10` | 0.2883 → 0.2607 | 0.85 → 1.08 | 3,305 → 309 | 89.1% → 0.5% |
| `LC-Full-JO` | `avg3_wh10` | 0.2942 → 0.2752 | 0.95 → 1.11 | 3,723 → 218 | 92.8% → 0.2% |
| `LC-Recent-JO` | `avg3_wh10` | 0.3225 → 0.2690 | 0.81 → 0.95 | 4,050 → 371 | 93.3% → 0.4% |
| `Naive-Last` | `avg3_wh10` | 0.3686 → 0.3670 | 1.99 → 2.21 | 3,376 → 0 | 92.0% → 0.2% |

- Smoothed PDE anchors reduce first-year roughness below 1% of observed roughness. Their period actuarial errors rise under the three-year averaging rule.
- Smoothed jump-off curves reduce median log-RMSE for Li-Lee-JO from 0.2883 to 0.2607.
- Restricting smoothing to the anchor year avoids the delay introduced by a trailing average. This restriction was motivated by the test results. With the same age smoothing, the PDE and Li-Lee-JO score 0.2486 and 0.2582. Country bootstrap intervals include zero for all three paired differences.

### Seed Sensitivity of `Wave-PDE-Global`

`Wave-PDE-Global` was refitted from 20 random seeds per sex with the published settings ([`results/multistart_summary.csv`](results/multistart_summary.csv), per population in [`results/multistart_per_pop.csv`](results/multistart_per_pop.csv)); the published seeds reproduce all 42 benchmark rows exactly.

- **Population-level variability is real in both sexes:** every population's log-RMSE varies by more than 1% across seeds (up to 33% for women, 11% for men). The female median ranges 0.2607–0.2940, the male 0.2412–0.2527. The published seeds are typical (7th of 20 in both sexes).
- **The conclusions hold for every seed:** over all 42 populations the median log-RMSE ranges 0.2500–0.2642, below `Li-Lee`'s 0.2672 for all 20 seed pairs but never significantly different from it, and $e_0$ MAE ranges 0.61–0.74 years against `Li-Lee`'s 1.29. The published 0.2513 is on the favourable side; a typical seed gives about 0.257.
- **Training loss is a poor guide:** its rank correlation with holdout error is +0.36 for women and -0.65 for men. The lowest-loss fit per sex (median 0.2536, $e_0$ MAE 0.63) and the 20-fit ensemble (0.2559, 0.66) trade a little median accuracy for better actuarial accuracy than the published fit (0.2513, 0.68).

### Preservation of Age Structure

Does diffusion erode genuine age structure? For every population, model and horizon, the young-adult accident hump's height above the adult Gompertz line, its peak age, and the adult (40–90) slope were measured on the forecast and on the observed curve in the same year, both lightly smoothed the same way ([`results/shape_summary.csv`](results/shape_summary.csv)).

- **Male accident hump understated:** `Wave-PDE-Global`'s male hump excess falls from 1.25 at $h=1$ to 0.95 at $h=16$ while the observed hump stays near 1.15 (median error -0.17 log units, a hump about 15% too low). All three PDEs show this, and their hump peak drifts about a year older, consistent with the adult advection mask still acting at reduced strength at ages 20–30.
- **Female hump preserved** by the pooled and UDE fits; `Wave-PDE-Const` understates it.
- **Adult slope:** `Wave-PDE-Global` flattens it by 4–5% by 2016; the other PDEs stay within 1–2%.
- **No worse in absolute terms:** the PDEs' hump errors are a bias rather than noise, and at $h=16$ `Wave-PDE-Global`'s absolute hump error is smaller than `Naive-Last`'s in 22/42 populations and than `Li-Lee`'s in 27/42 (not significant).

### Hump-Preserving Masks

Five alternative gating masks (adult advection mask moved above the hump, a dip in the diffusion mask across ages 15–35, or both) were compared with the default on the validation split and evaluated once on the holdout ([`results/hump_masks_summary.csv`](results/hump_masks_summary.csv)). The selected variant removes `Wave-PDE-Global`'s drift of the hump peak and trims the male hump bias (−0.169 → −0.136), but does not improve the absolute hump error significantly and costs `Wave-PDE-Const` a little accuracy; moving the adult mask alone makes the hump error worse. The source of the residual bias is unresolved. An age-uniform vertical shift cancels from the hump statistic.

### Learnt Year-2000 Global Adult Wave-Speed Formulae (STLSQ, ages 40–99)

Over the basis $\Phi(x) = [1,\; \tilde{x}_a,\; \tilde{x}_a^2,\; \exp(-((x-65)/12)^2)]$ with $\tilde{x}_a = (x-65)/25$, sparse regression ([`results/sindy_wave_laws.csv`](results/sindy_wave_laws.csv)) zeroes out the mid-life Gaussian peak at age 65 ($R^2 \le 0.014$) and retains a three-term concave quadratic in both sexes:

- **Female** ($R^2 = 1.000$, $\mathrm{RMSE} = 0.0006$, $\mathrm{BIC} = -871.6$):
  $$v^{\mathrm{STLSQ}}_{\mathrm{glob,F}}(x, 2000) = 0.463 + 0.078\,\tilde{x}_a - 0.024\,\tilde{x}_a^2$$
- **Male** ($R^2 = 1.000$, $\mathrm{RMSE} = 0.0019$, $\mathrm{BIC} = -740.7$):
  $$v^{\mathrm{STLSQ}}_{\mathrm{glob,M}}(x, 2000) = 0.540 + 0.170\,\tilde{x}_a - 0.044\,\tilde{x}_a^2$$

Because the field comes from a smooth 2→4→2 `tanh` network and the library has four terms, the near-perfect fit mainly reflects that smoothness: the quadratics are a compact description of the fitted model, not a discovered law of mortality.

The fitted transport velocity is $v_c(x,t)=\min(\alpha_c v_{\mathrm{glob}}(x,t),1)$. The cap binds at 34 adult ages for Finnish men in 2000 and 36 in 2016. The [velocity audit](results/velocity_audit.csv) also reports how wide the near-minimum loss regions are for the constant model. Velocity and vertical drift can offset each other.

### Forecast Smoothness

Accuracy averages over cells, so we also measure how smooth each forecast age profile is: the mean squared second age-difference of $\ln \hat{m}_{x,t}$ over ages 2–99 (excluding the genuine drop from age 0 to 1), reported as a share of the roughness of the observed holdout data ([`results/smoothness_summary.csv`](results/smoothness_summary.csv), per population in [`results/smoothness_metrics.csv`](results/smoothness_metrics.csv)). Observed rates include sampling noise, so a share below 100% means smoother than the raw data, not more accurate.

| Model | Ages 2–39 | Ages 40–99 | $h=1$ (2001) | $h=16$ (2016) | Med. log-RMSE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Wave-PDE-Global` | 2.2% | 0.7% | 28.3% | 0.3% | 0.2513 |
| `Wave-PDE-UDE` | 2.2% | 1.4% | 30.7% | 0.3% | 0.2589 |
| `Wave-PDE-Const` | 2.1% | 1.6% | 32.8% | 0.3% | 0.2604 |
| `Li-Lee` | 2.8% | 14.2% | 6.5% | 3.2% | 0.2672 |
| `LG-AutoRegNet` | 54.1% | 58.3% | 90.2% | 41.5% | 0.2754 |
| `Li-Lee-JO` | 51.8% | 108.4% | 89.1% | 51.0% | 0.2883 |
| `LC-Full-JO` | 65.4% | 111.2% | 92.8% | 62.6% | 0.2942 |
| `LC-Recent` | 22.1% | 33.4% | 18.1% | 31.5% | 0.2977 |
| `LC-Full` | 7.1% | 18.3% | 8.2% | 10.4% | 0.3100 |
| `LC-Recent-JO` | 76.3% | 122.1% | 93.3% | 84.6% | 0.3225 |
| `MP-EmbedNet` | 0.4% | 5.0% | 0.8% | 0.4% | 0.3389 |
| `Naive-Last` | 60.4% | 105.7% | 92.0% | 55.7% | 0.3686 |
| `BlackBox-MLP` | 0.3% | <0.1% | 0.4% | 0.2% | 0.3974 |

- **Adult ages:** the PDE forecasts are the smoothest of the accurate models, at 0.7–1.6% of observed roughness against 14.2% for `Li-Lee` and 18–33% for Lee–Carter. Only `BlackBox-MLP` is smoother, and it is also the least accurate.
- **Short horizons:** every PDE forecast starts from the observed year-2000 curve and inherits its noise, keeping 28–33% of observed roughness at $h=1$ (four to five times `Li-Lee`). The discrete dynamics damp it, and by $h=16$ the PDEs are about ten times smoother than `Li-Lee`. `LG-AutoRegNet`, also anchored but without diffusion, keeps 90% at $h=1$ and 42% at $h=16$.
- **Example:** Ireland Male has zero deaths at ages 8 and 13 in 2000, which enter the anchor at the floor $\ln 10^{-6}$. `Wave-PDE-Global` diffuses these spikes away by 2016, whereas `LG-AutoRegNet` carries them through the whole horizon (Figure 3 in the paper, [`plots/fig5_forecast_age_profiles.png`](plots/fig5_forecast_age_profiles.png); age curves for the four case-study populations in [`results/forecast_age_curves.csv`](results/forecast_age_curves.csv)).

## Repository Layout

```text
.
├── Project.toml                         # Portable Julia dependencies (no local paths)
├── Manifest.toml                        # Exact package versions used for the results (Julia 1.13.5)
├── paper/
│   ├── mortality_wave_pde.tex           # Self-contained arXiv preprint source
│   └── mortality_wave_pde.pdf           # Compiled working paper
├── src/
│   └── MortalityWavePDE.jl              # ADR PDE solver, block-separable grad_g!, SVD & STLSQ
├── scripts/
│   ├── fetch_hmd_multi.py               # Fetches the 21 complete HMD 1x1 tables on demand
│   ├── verify_and_synthetic.jl          # Solver/AD verification & synthetic twin recovery
│   ├── run_hmd_benchmark.jl             # Trains PDE + classical baselines & profile audit
│   ├── run_richman_baselines.jl         # Controlled MP-EmbedNet & LG-AutoRegNet baselines
│   ├── run_jumpoff_baselines.jl         # Lee–Miller jump-off variants of LC-Full, LC-Recent & Li-Lee
│   ├── run_validation_split.jl          # Re-selects PDE settings on a 1950–1990 / 1991–2000 split
│   ├── run_validated_refit.jl           # Holdout metrics for the validation-selected settings
│   ├── run_anchor_smoothing.jl          # Raw vs smoothed forecast anchors for all anchored models
│   ├── run_multistart_global.jl         # Wave-PDE-Global refitted from 20 seeds per sex
│   ├── run_shape_check.jl               # Accident-hump and adult-slope preservation by horizon
│   ├── run_hump_masks.jl                # Alternative gating masks for the accident hump
│   ├── check_reproducibility.jl         # CI check: re-fits 9 quick models and compares with committed results
│   ├── summarise_results.py             # Builds summary, sex, paired-test & smoothness CSVs
│   └── make_figures.py                  # Generates the six 300-DPI manuscript figures
├── data/
│   └── hmd_cohort_summary.csv           # Panel coverage summary (raw HMD CSVs excluded)
├── results/                             # Canonical verification, benchmark & STLSQ CSVs
└── plots/                               # Manuscript PNG figures (fig1–fig9)
```

## Rebuilding the paper

Changes to the manuscript alone require only the Tectonic step. To regenerate the tables and figures from the saved fits, use the Python steps in part 3 below. The spatial check and projection plot also use the local HMD panel. The published LaTeX tables are embedded, so compare their entries with the regenerated CSVs after changing a model or statistic.

The benchmark and the follow-up experiments have separate entry points. Changes to the rolling protocol or the ablations require `run_revision.jl` and `review_checks.py`. Changes to the long-range scenario require `project_2050.jl` and `plot_projection.py`. The conditional profiles and symbolic check use `export_pooled_fits.jl` to save the six shared networks and country coefficients, `conditional_fields.jl` to refit country terms and `summarise_fields.py` to summarise forecasts and draw the loss surfaces. The historical interval check needs only `revision_per_pop.csv` and `cohort_intervals.py`. Changes to the shared solver can affect all experiments.

The population-specific UDE experiment starts from `ude_fits.csv`, which stores the trained weights and the five raw mechanistic parameters. Re-run `export_ude_fits.jl` only when changing the neural training. The symbolic experiment uses the original panel and those saved weights. It checks synthetic sparse recovery and the discrete RK4 gradient before running. Each forecast is compared with tighter tolerances and a separate RK4 rollout. Run the two Julia scripts with fewer threads if memory is limited.

In `ude_paths.csv`, filter on `selected=1` for the deployed equations. The labels `x` and `s` mean normalised age (age minus 50, divided by 50) and saturating time tanh((year − 1980)/18). Repeated letters denote products. The velocity correction enters before softplus and the cap. Multiply the reaction correction by 0.04. In `ude_refits.csv` the intercepts are absorbed into the mechanistic parameters, and only the selected non-constant terms are eligible for fitting. The raw transformations are the same as in `vr_ude`. The independent refit uses the original mechanistic starting values and zero polynomial coefficients.

## Reproducing the Results

Raw HMD CSV tables are excluded from version control in line with HMD redistribution guidelines and repository hygiene. To reproduce all outputs from scratch:

```bash
# 1. Download the 21 complete HMD 1x1 tables (1950–2016, ages 0–99)
python3 scripts/fetch_hmd_multi.py

# 2. Instantiate the portable Julia environment and run verification + benchmarks
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/verify_and_synthetic.jl
julia --project=. scripts/run_hmd_benchmark.jl
julia --project=. scripts/run_richman_baselines.jl
julia --project=. scripts/run_jumpoff_baselines.jl
julia --project=. scripts/run_validation_split.jl   # ~75 min on a phone
julia --project=. scripts/run_validated_refit.jl
julia --project=. scripts/run_anchor_smoothing.jl  # ~65 min on a phone
julia --project=. scripts/run_multistart_global.jl  # ~25 min on a phone
julia --project=. scripts/run_shape_check.jl        # ~13 min on a phone
julia --project=. scripts/run_hump_masks.jl         # ~23 min on a phone

# Additional refits for the revised paper
julia --project=. scripts/run_revision.jl
julia --project=. scripts/project_2050.jl
julia --project=. scripts/export_pooled_fits.jl
julia --project=. scripts/conditional_fields.jl
julia -t4 --project=. scripts/export_ude_fits.jl
julia -t4 --project=. scripts/symbolic_ude.jl
julia -t4 --project=. scripts/trajectory_ude.jl

# 3. Summarise metrics, build figures, and compile the preprint
python3 scripts/summarise_results.py
python3 scripts/review_checks.py
python3 scripts/cohort_intervals.py
python3 scripts/summarise_fields.py
python3 scripts/summarise_ude.py
python3 scripts/summarise_trajectory.py
python3 scripts/plot_ude.py
python3 scripts/spatial_check.py
python3 scripts/make_figures.py
python3 scripts/plot_projection.py
(cd paper && tectonic mortality_wave_pde.tex)
```

All Julia benchmarks run on CPU with `OrdinaryDiffEqTsit5` and `ForwardDiff` (no GPU required).

CI re-fits the nine quick models on every push (`scripts/check_reproducibility.jl`) against the committed results, using the committed `Manifest.toml` and Julia 1.13.5. The classical models reproduce exactly and `Wave-PDE-Const` to within 10⁻⁵. The pooled male `Wave-PDE-Global` fit is sensitive to floating-point differences between machines: on GitHub's x86 runners 7 of 21 male populations move by more than 1% in log-RMSE (at most 8.7%), the female fit is unchanged, and the median log-RMSE stays put (0.2506 against 0.2513), so CI checks that model in aggregate.

## Known Limitations & v2 Roadmap

The working paper is explicitly exploratory. Key gaps identified during internal review form the roadmap below. Further improvements from the December 2026 review, including the forecast-smoothness follow-ups, are tracked in [TODO.md](TODO.md). Together they form the roadmap for a stronger v2 revision:

1. **Transport and drift.** The [conditional profiles](results/conditional_summary.csv) hold the shared network fixed and refit the other country coefficients. All 42 multiplier minima are interior, but eight near-minimum regions reach a grid edge. [Japan and Finland](plots/fig8_conditional_profiles.png) illustrate the compensation between transport and drift. Joint profiling with the shared weights re-estimated remains open.
2. **Closed-loop verification.** Across three paired starts, replacing the velocity with a joint age–time quadratic increased median log-RMSE relative to matched country refits. For the benchmark start the change was 0.2486 to 0.2560. Removing country drift raised it to 0.3207, or 0.3238 with the extended grid. These [refits](results/field_summary.csv) retain the neural reaction term. The separate population-specific UDE experiment above replaces both corrections. Replacing the pooled reaction field remains open.
3. **Actuarial uncertainty.** Historical error bands for 15-year temporary cohort annuities showed unstable coverage across two origins. Future work could incorporate death counts and exposures and propagate parameter and trend uncertainty into cohort values.
4. **Broader baselines and temporal splits.** The current five origins end in 2000. A prospective test would require a frozen model and later mortality data. The 2050 projections extrapolate from 2016 and cannot evaluate subsequent shocks.

## Licence & Attribution

The source code, scripts, and documentation in this repository are released under the [MIT License](LICENSE). Raw mortality data originate from the [Human Mortality Database](https://www.mortality.org) (University of California, Berkeley, and Max Planck Institute for Demographic Research), are retrieved on demand by `scripts/fetch_hmd_multi.py`, and remain subject to the Human Mortality Database User Agreement.
