# Full-Lifespan Human Mortality as a Travelling-Wave Advection–Diffusion–Reaction PDE

[![CI](https://github.com/patrickm663/Mortality-Wave-PDE/actions/workflows/ci.yml/badge.svg)](https://github.com/patrickm663/Mortality-Wave-PDE/actions/workflows/ci.yml)

> **AI-Assisted Research Note (v1 Working Paper):** This repository and its accompanying preprint—including the Julia and Python codebase, numerical verification routines, empirical benchmark runs, figures, and manuscript text—were generated with **Antigravity (AGY)** under Patrick Moehrke's steering, problem formulation, experimental design choices, and review. All reported numbers are produced directly from the committed verification and benchmark scripts. This is shared transparently as an exploratory v1 working paper alongside its known limitations and v2 roadmap.

## Overview

Classical actuarial mortality models (Lee–Carter, Li–Lee) and multi-population neural networks forecast log central mortality rates without explicitly encoding the transport coupling temporal decline ($\partial_t \ln m$) to the local age slope of senescence ($\partial_x \ln m$). This study formulates full-lifespan human mortality across ages $0$–$99$ as a one-dimensional advection–diffusion–reaction (ADR) partial differential equation solved via the Method of Lines in a Universal Differential Equation (UDE) framework:

$$\frac{\mathrm{d}u_j}{\mathrm{d}t} = -w_{\mathrm{adult}}(x_j)\,v_\theta(x_j, t)\,\mathcal{D}_x^- u_j + w_D(x_j)\,D\,\mathcal{D}_{xx} u_j - r_\phi(x_j, t),$$

where $u(x,t) = \ln m(x,t)$, $w_{\mathrm{adult}}(x) = \mathrm{sigmoid}((x-30)/6)$, and $w_D(x) = \mathrm{sigmoid}((x-5)/2)$. In `Wave-PDE-Global`, one shared 20-parameter neural field $(v_{\mathrm{glob}}, r_{\mathrm{glob}})$ is pooled across all 21 complete Human Mortality Database (HMD) countries per sex (42 sex–country populations, 281,400 total cells), while each country adapts through four scalars ($\alpha_c, \beta_c, D_c, r_{\infty,c}$)—5.0 effective parameters per population.

Trained strictly on **1950–2000** (214,200 cells) and evaluated on **2001–2016** (67,200 cells), the PDE family is benchmarked against classical single- and multi-population baselines (`Naive-Last`, `LC-Full`, `LC-Recent`, `Li-Lee`, `BlackBox-MLP`) and two controlled, gradient-verified adaptations of the Richman–Wüthrich–Perla–Scognamiglio multi-population deep-learning literature (`MP-EmbedNet` and `LG-AutoRegNet`).

## Headline Out-of-Sample Results (`2001–2016`, 42 Populations)

All figures below come directly from [`results/summary_overall.csv`](results/summary_overall.csv).

| Model | Eff. $p$/pop | Med. log-RMSE [95% Boot. CI] | Mean log-RMSE | Mean $\mathrm{RW}_{10^4}$ | $e_0$ MAE (Bias) | $a_{65}$ MAE (Bias) | Adult Inv. (/39,648) |
| :--- | ---: | :---: | ---: | ---: | :---: | :---: | ---: |
| `Wave-PDE-Global` | 5.0 | **0.2513** [0.2332, 0.2968] | 0.2912 | 2.70 | 0.68 (**-0.14**) | **2.41%** (-0.69%) | 24 |
| `Wave-PDE-UDE` | 25.0 | 0.2589 [0.2299, 0.3210] | 0.2945 | 3.10 | **0.67** (-0.25) | 2.42% (-1.29%) | 52 |
| `Wave-PDE-Const` | 5.0 | 0.2604 [0.2209, 0.3010] | **0.2894** | **1.88** | 0.78 (-0.60) | 3.04% (-2.72%) | 49 |
| `Li-Lee` | 211.6 | 0.2672 [0.2429, 0.3316] | 0.3056 | 2.39 | 1.29 (-1.06) | 4.72% (-4.20%) | 478 |
| `LG-AutoRegNet` | 13.0 | 0.2754 [0.2336, 0.3357] | 0.3289 | 2.66 | 1.23 (-1.22) | 5.72% (-5.72%) | 2,008 |
| `Li-Lee-JO` | 211.6 | 0.2883 [0.2368, 0.3456] | 0.3185 | 3.17 | 0.85 (-0.76) | 3.10% (-2.95%) | 3,305 |
| `LC-Full-JO` | 202.0 | 0.2942 [0.2615, 0.3522] | 0.3432 | 3.22 | 0.95 (-0.85) | 3.32% (-3.11%) | 3,723 |
| `LC-Recent` | 202.0 | 0.2977 [0.2565, 0.3950] | 0.3420 | 3.34 | 1.04 (-0.87) | 3.35% (-2.92%) | 1,669 |
| `LC-Full` | 202.0 | 0.3100 [0.2500, 0.3512] | 0.3348 | 70.75 | 1.51 (-1.37) | 5.65% (-5.27%) | 1,121 |
| `LC-Recent-JO` | 202.0 | 0.3225 [0.2564, 0.3765] | 0.3537 | 3.13 | 0.81 (-0.67) | 2.65% (-2.27%) | 4,050 |
| `MP-EmbedNet` | 23.5 | 0.3389 [0.3032, 0.4056] | 0.3777 | 10.03 | 0.96 (-0.21) | 2.78% (**-0.47%**) | 0 |
| `Naive-Last` | 0.0 | 0.3686 [0.3355, 0.4238] | 0.4061 | 2.79 | 1.99 (-1.99) | 5.91% (-5.90%) | 3,376 |
| `BlackBox-MLP` | 33.0 | 0.3974 [0.3622, 0.4422] | 0.4179 | 2.45 | 1.75 (-1.73) | 6.11% (-6.09%) | 0 |

The `-JO` rows are jump-off variants (Lee & Miller, 2001) of the factor models: they start from the observed year-2000 curve, as the PDEs do, and add each model's projected change. Anchoring alone does not close the gap: `Wave-PDE-Global` still beats `LC-Full-JO`, `LC-Recent-JO` and `Li-Lee-JO` on 41, 40 and 35 of 42 populations (Holm-adjusted Wilcoxon $p \le 9.1 \times 10^{-6}$). Jump-off anchoring removes `LC-Full`'s old-age raw-rate blow-up (70.75 → 3.22) but makes `LC-Recent` and `Li-Lee` worse, because the raw 2000 curve's sampling noise is carried through all 16 years (3,305–4,050 adult inversions).

### Validation-Split Tuning

The PDE settings (regularisation, gating masks, wave-speed prior, optimiser budgets) were chosen during development that could see the 2001–2016 holdout, so they were re-selected without it: fit on 1950–1990, forecast 1991–2000 from the observed 1990 curve, vary each setting one at a time, and keep the configuration with the lowest median validation log-RMSE ([`results/validation_grid.csv`](results/validation_grid.csv)).

- **Low sensitivity:** every single-setting change moves `Wave-PDE-Global`'s median validation error by under 3%; `Wave-PDE-Const` moves even less. Combining the per-setting winners did not help.
- **Selected:** twice the optimiser iterations for `Wave-PDE-Global`, and an adult-mask width of 4 for `Wave-PDE-Const`.
- **Holdout:** the validated `Wave-PDE-Global` has median log-RMSE 0.2553 [0.2213, 0.2939] (default 0.2513), but beats the default on 28/42 populations (Holm-adjusted Wilcoxon $p = 0.031$) and cuts $e_0$ MAE from 0.68 to 0.54 years and $a_{65}$ MAE from 2.41% to 2.04%. It stays statistically tied with `Li-Lee` (25/42 wins, $p = 0.050$). The published results are not an artefact of tuning on the holdout ([`results/validation_summary.csv`](results/validation_summary.csv), [`results/validation_paired_tests.csv`](results/validation_paired_tests.csv)).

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

- **PDEs:** the smoothed anchor removes the inherited noise (first-year roughness under 1%, adult inversions near zero) without changing accuracy (Holm-adjusted $p = 1.0$).
- **Jump-off factor models:** large gains (`Li-Lee-JO` 0.2883 → 0.2607, 34/42 populations). With smoothed anchors they tie `Wave-PDE-Global` on log-RMSE (21/42, $p = 1.0$) but still trail it on $e_0$ and $a_{65}$.
- **Lag trade-off and the fix:** every model first chose a three-year average, which sits about a year behind 2000 and raises $e_0$ and $a_{65}$ errors on the holdout. Adding $e_0$ and $a_{65}$ to the validation criterion does not help, because on the 1991–2000 validation decade the lag *improves* them: its effect depends on whether improvement is accelerating. Excluding lagged anchors by construction and choosing among the raw curve and its age-only smoothings by a composite validation score (log-RMSE, $e_0$ and $a_{65}$, each relative to raw) improves every anchored model on the holdout with $e_0$ and $a_{65}$ unchanged: `Wave-PDE-Global` 0.2513 → 0.2486 (33/42 populations, no adult inversions), `Li-Lee-JO` 0.2883 → 0.2582. On these anchors the two are tied (23/42, $p = 0.68$), and the PDE keeps its $e_0$ and $a_{65}$ lead. The lag-free rule was prompted by the holdout result but also follows from first principles: a trailing average always lags a trend.

### Seed Sensitivity of `Wave-PDE-Global`

`Wave-PDE-Global` was refitted from 20 random seeds per sex with the published settings ([`results/multistart_summary.csv`](results/multistart_summary.csv), per population in [`results/multistart_per_pop.csv`](results/multistart_per_pop.csv)); the published seeds reproduce all 42 benchmark rows exactly.

- **Population-level variability is real in both sexes:** every population's log-RMSE varies by more than 1% across seeds (up to 33% for women, 11% for men). The female median ranges 0.2607–0.2940, the male 0.2412–0.2527. The published seeds are typical (7th of 20 in both sexes).
- **The conclusions hold for every seed:** over all 42 populations the median log-RMSE ranges 0.2500–0.2642, below `Li-Lee`'s 0.2672 for all 20 seed pairs but never significantly different from it, and $e_0$ MAE ranges 0.61–0.74 years against `Li-Lee`'s 1.29. The published 0.2513 is on the favourable side; a typical seed gives about 0.257.
- **Training loss is a poor guide:** its rank correlation with holdout error is +0.36 for women and -0.65 for men. The lowest-loss fit per sex (median 0.2536, $e_0$ MAE 0.63) and the 20-fit ensemble (0.2559, 0.66) trade a little median accuracy for better actuarial accuracy than the published fit (0.2513, 0.68).

### Preservation of Age Structure

Does diffusion erode genuine age structure? For every population, model and horizon, the young-adult accident hump's height above the adult Gompertz line, its peak age, and the adult (40–90) slope were measured on the forecast and on the observed curve in the same year, both lightly smoothed the same way ([`results/shape_summary.csv`](results/shape_summary.csv)).

- **Male accident hump understated:** `Wave-PDE-Global`'s male hump excess falls from 1.25 at $h=1$ to 0.95 at $h=16$ while the observed hump stays near 1.15 (median error -0.17 log units, a hump about 15% too low). All three PDEs show this, and their hump peak drifts about a year older, consistent with the adult advection mask still acting at reduced strength at ages 20–30.
- **Female hump preserved** by the pooled and UDE fits; `Wave-PDE-Const` understates it.
- **Adult slope:** `Wave-PDE-Global` flattens it by 4–5% by 2016 (from its age-increasing wave speed, not from diffusion); the other PDEs stay within 1–2%.
- **No worse in absolute terms:** the PDEs' hump errors are a bias rather than noise, and at $h=16$ `Wave-PDE-Global`'s absolute hump error is smaller than `Naive-Last`'s in 22/42 populations and than `Li-Lee`'s in 27/42 (not significant).

### Hump-Preserving Masks

Five alternative gating masks (adult advection mask moved above the hump, a dip in the diffusion mask across ages 15–35, or both) were compared with the default on the validation split and evaluated once on the holdout ([`results/hump_masks_summary.csv`](results/hump_masks_summary.csv)). The selected variant removes `Wave-PDE-Global`'s drift of the hump peak and trims the male hump bias (−0.169 → −0.136), but does not improve the absolute hump error significantly and costs `Wave-PDE-Const` a little accuracy; moving the adult mask alone makes the hump error worse. The default masks are kept: most of the remaining bias presumably comes from the reaction terms rather than from transport or diffusion.

### Learnt Year-2000 Global Adult Wave-Speed Formulae (STLSQ, ages 40–99)

Over the basis $\Phi(x) = [1,\; \tilde{x}_a,\; \tilde{x}_a^2,\; \exp(-((x-65)/12)^2)]$ with $\tilde{x}_a = (x-65)/25$, sparse regression ([`results/sindy_wave_laws.csv`](results/sindy_wave_laws.csv)) zeroes out the mid-life Gaussian peak at age 65 ($R^2 \le 0.014$) and retains a three-term concave quadratic in both sexes:

- **Female** ($R^2 = 1.000$, $\mathrm{RMSE} = 0.0006$, $\mathrm{BIC} = -871.6$):
  $$v^{\mathrm{STLSQ}}_{\mathrm{glob,F}}(x, 2000) = 0.463 + 0.078\,\tilde{x}_a - 0.024\,\tilde{x}_a^2$$
- **Male** ($R^2 = 1.000$, $\mathrm{RMSE} = 0.0019$, $\mathrm{BIC} = -740.7$):
  $$v^{\mathrm{STLSQ}}_{\mathrm{glob,M}}(x, 2000) = 0.540 + 0.170\,\tilde{x}_a - 0.044\,\tilde{x}_a^2$$

Because the field comes from a smooth 2→4→2 `tanh` network and the library has four terms, the near-perfect fit mainly reflects that smoothness: the quadratics are a compact description of the fitted model, not a discovered law of mortality.

Each country's physical postponement speed (years of biological ageing postponed per calendar year) is scaled via $v_c(x, t) = \alpha_c\,v_{\mathrm{glob}}(x, t)$ ([`results/country_wave_multipliers.csv`](results/country_wave_multipliers.csv)).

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
- **Short horizons:** every PDE forecast starts from the observed year-2000 curve and inherits its noise, keeping 28–33% of observed roughness at $h=1$ (four to five times `Li-Lee`). Age diffusion removes it, and by $h=16$ the PDEs are about ten times smoother than `Li-Lee`. `LG-AutoRegNet`, also anchored but without diffusion, keeps 90% at $h=1$ and 42% at $h=16$.
- **Example:** Ireland Male has zero deaths at ages 8 and 13 in 2000, which enter the anchor at the floor $\ln 10^{-6}$. `Wave-PDE-Global` diffuses these spikes away by 2016, whereas `LG-AutoRegNet` carries them through the whole horizon (Figure 3 in the paper, [`plots/fig5_forecast_age_profiles.png`](plots/fig5_forecast_age_profiles.png); age curves for the four case-study populations in [`results/forecast_age_curves.csv`](results/forecast_age_curves.csv)).

## Repository Layout

```text
.
├── Project.toml                         # Portable Julia dependencies (no local paths)
├── Manifest.toml                        # Exact package versions used for the results (Julia 1.13.5)
├── paper/
│   ├── mortality_wave_pde.tex           # Self-contained arXiv preprint source
│   └── mortality_wave_pde.pdf           # Compiled v1 working paper (24 pages)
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
└── plots/                               # Manuscript PNG figures (fig1–fig6)
```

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

# 3. Summarise metrics, build figures, and compile the preprint
python3 scripts/summarise_results.py
python3 scripts/make_figures.py
(cd paper && tectonic mortality_wave_pde.tex)
```

All Julia benchmarks run on CPU with `OrdinaryDiffEqTsit5` and `ForwardDiff` (no GPU required).

CI re-fits the nine quick models on every push (`scripts/check_reproducibility.jl`) against the committed results, using the committed `Manifest.toml` and Julia 1.13.5. The classical models reproduce exactly and `Wave-PDE-Const` to within 10⁻⁵. The pooled male `Wave-PDE-Global` fit is sensitive to floating-point differences between machines: on GitHub's x86 runners 7 of 21 male populations move by more than 1% in log-RMSE (at most 8.7%), the female fit is unchanged, and the median log-RMSE stays put (0.2506 against 0.2513), so CI checks that model in aggregate.

## Known Limitations & v2 Roadmap

The v1 working paper is explicitly exploratory. Key gaps identified during internal review form the roadmap below. Further improvements from the December 2026 review, including the forecast-smoothness follow-ups, are tracked in [TODO.md](TODO.md). Together they form the roadmap for a stronger v2 revision:

1. **Advection–drift collinearity in `Wave-PDE-Global`:** On the adult Gompertz wall, horizontal advection ($-\alpha_c v_{\mathrm{glob}}\partial_x u$) and constant vertical drift ($-r_{\infty,c}$) are nearly collinear, allowing extreme multipliers (such as Finland Male at $\alpha_c = 1.83$ with $r_{\infty,c} = -0.0193$) that also hit the hard `min(..., 1.0)` velocity clamp. The current profile-likelihood audit covers `Wave-PDE-Const` only; v2 should run a 2D identifiability audit on `Wave-PDE-Global` directly and evaluate constraining $r_{\infty,c}$ or applying hierarchical shrinkage on $\alpha_c$.
2. **Closed-loop symbolic verification:** STLSQ is currently fitted post hoc to the year-$2000$ slice of $v_{\mathrm{glob}}(x,t)$. Refitting a closed-loop `Wave-PDE-Symbolic` model with the quadratic plugged back into the PDE, distilling $(x,t)$ jointly, and running multi-seed stability checks will confirm whether the shape is structural rather than architecture-dependent.
3. **Actuarial valuation, likelihood, and uncertainty quantification:** Period annuity valuation $a_{65}(t)$ should be complemented with realised cohort temporary annuities ($a_{65:\overline{16}|}$), an exposure-weighted Poisson death-count likelihood (removing the $10^{-6}$ floor), and predictive intervals or reserve quantiles suitable for Solvency II longevity capital analysis.
4. **Broader baselines, temporal splits, and coherence checks:** Adding Cairns–Blake–Dowd (M5–M7), Age–Period–Cohort (APC), an empirical `LocalGLMnet` baseline, and neural ensembling across rolling-origin cutoffs (including post-2016 / COVID-19 releases), alongside Male–Female mortality-ratio crossover checks and $(x,t)$ residual heatmaps, will provide a substantially stronger empirical evaluation.

## Licence & Attribution

The source code, scripts, and documentation in this repository are released under the [MIT License](LICENSE). Raw mortality data originate from the [Human Mortality Database](https://www.mortality.org) (University of California, Berkeley, and Max Planck Institute for Demographic Research), are retrieved on demand by `scripts/fetch_hmd_multi.py`, and remain subject to the Human Mortality Database User Agreement.
