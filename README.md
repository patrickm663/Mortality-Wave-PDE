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
| `LC-Recent` | 202.0 | 0.2977 [0.2565, 0.3950] | 0.3420 | 3.34 | 1.04 (-0.87) | 3.35% (-2.92%) | 1,669 |
| `LC-Full` | 202.0 | 0.3100 [0.2500, 0.3512] | 0.3348 | 70.75 | 1.51 (-1.37) | 5.65% (-5.27%) | 1,121 |
| `MP-EmbedNet` | 23.5 | 0.3389 [0.3032, 0.4056] | 0.3777 | 10.03 | 0.96 (-0.21) | 2.78% (**-0.47%**) | 0 |
| `Naive-Last` | 0.0 | 0.3686 [0.3355, 0.4238] | 0.4061 | 2.79 | 1.99 (-1.99) | 5.91% (-5.90%) | 3,376 |
| `BlackBox-MLP` | 33.0 | 0.3974 [0.3622, 0.4422] | 0.4179 | 2.45 | 1.75 (-1.73) | 6.11% (-6.09%) | 0 |

### Learnt Year-2000 Global Adult Wave-Speed Formulae (STLSQ, ages 40–99)

Over the basis $\Phi(x) = [1,\; \tilde{x}_a,\; \tilde{x}_a^2,\; \exp(-((x-65)/12)^2)]$ with $\tilde{x}_a = (x-65)/25$, sparse regression ([`results/sindy_wave_laws.csv`](results/sindy_wave_laws.csv)) zeroes out the mid-life Gaussian peak at age 65 ($R^2 \le 0.014$) and retains a three-term concave quadratic in both sexes:

- **Female** ($R^2 = 1.000$, $\mathrm{RMSE} = 0.0006$, $\mathrm{BIC} = -871.6$):
  $$v^{\mathrm{STLSQ}}_{\mathrm{glob,F}}(x, 2000) = 0.463 + 0.078\,\tilde{x}_a - 0.024\,\tilde{x}_a^2$$
- **Male** ($R^2 = 1.000$, $\mathrm{RMSE} = 0.0019$, $\mathrm{BIC} = -740.7$):
  $$v^{\mathrm{STLSQ}}_{\mathrm{glob,M}}(x, 2000) = 0.540 + 0.170\,\tilde{x}_a - 0.044\,\tilde{x}_a^2$$

Each country's physical postponement speed (years of biological ageing postponed per calendar year) is scaled via $v_c(x, t) = \alpha_c\,v_{\mathrm{glob}}(x, t)$ ([`results/country_wave_multipliers.csv`](results/country_wave_multipliers.csv)).

## Repository Layout

```text
.
├── Project.toml                         # Portable Julia dependencies (no local paths)
├── paper/
│   ├── mortality_wave_pde.tex           # Self-contained arXiv preprint source
│   └── mortality_wave_pde.pdf           # Compiled v1 working paper (14 pages)
├── src/
│   └── MortalityWavePDE.jl              # ADR PDE solver, block-separable grad_g!, SVD & STLSQ
├── scripts/
│   ├── fetch_hmd_multi.py               # Fetches the 21 complete HMD 1x1 tables on demand
│   ├── verify_and_synthetic.jl          # Solver/AD verification & synthetic twin recovery
│   ├── run_hmd_benchmark.jl             # Trains PDE + classical baselines & profile audit
│   ├── run_richman_baselines.jl         # Controlled MP-EmbedNet & LG-AutoRegNet baselines
│   ├── summarise_results.py             # Builds canonical summary, age-band, sex & test CSVs
│   └── make_figures.py                  # Generates the four 300-DPI manuscript figures
├── data/
│   └── hmd_cohort_summary.csv           # Panel coverage summary (raw HMD CSVs excluded)
├── results/                             # Canonical verification, benchmark & STLSQ CSVs
└── plots/                               # Manuscript PNG figures (fig1–fig4)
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

# 3. Summarise metrics, build figures, and compile the preprint
python3 scripts/summarise_results.py
python3 scripts/make_figures.py
(cd paper && tectonic mortality_wave_pde.tex)
```

All Julia benchmarks run on CPU with `OrdinaryDiffEqTsit5` and `ForwardDiff` (no GPU required).

## Known Limitations & v2 Roadmap

The v1 working paper is explicitly exploratory. Key gaps identified during internal review form the roadmap for a stronger v2 revision:

1. **Advection–drift collinearity in `Wave-PDE-Global`:** On the adult Gompertz wall, horizontal advection ($-\alpha_c v_{\mathrm{glob}}\partial_x u$) and constant vertical drift ($-r_{\infty,c}$) are nearly collinear, allowing extreme multipliers (such as Finland Male at $\alpha_c = 1.83$ with $r_{\infty,c} = -0.0193$) that also hit the hard `min(..., 1.0)` velocity clamp. The current profile-likelihood audit covers `Wave-PDE-Const` only; v2 should run a 2D identifiability audit on `Wave-PDE-Global` directly and evaluate constraining $r_{\infty,c}$ or applying hierarchical shrinkage on $\alpha_c$.
2. **Closed-loop symbolic verification:** STLSQ is currently fitted post hoc to the year-$2000$ slice of $v_{\mathrm{glob}}(x,t)$. Refitting a closed-loop `Wave-PDE-Symbolic` model with the quadratic plugged back into the PDE, distilling $(x,t)$ jointly, and running multi-seed stability checks will confirm whether the shape is structural rather than architecture-dependent.
3. **Actuarial valuation, likelihood, and uncertainty quantification:** Period annuity valuation $a_{65}(t)$ should be complemented with realised cohort temporary annuities ($a_{65:\overline{16}|}$), an exposure-weighted Poisson death-count likelihood (removing the $10^{-6}$ floor), and predictive intervals or reserve quantiles suitable for Solvency II longevity capital analysis.
4. **Broader baselines, temporal splits, and coherence checks:** Adding Cairns–Blake–Dowd (M5–M7), Age–Period–Cohort (APC), an empirical `LocalGLMnet` baseline, and neural ensembling across rolling-origin cutoffs (including post-2016 / COVID-19 releases), alongside Male–Female mortality-ratio crossover checks and $(x,t)$ residual heatmaps, will provide a substantially stronger empirical evaluation.

## Licence & Attribution

The source code, scripts, and documentation in this repository are released under the [MIT License](LICENSE). Raw mortality data originate from the [Human Mortality Database](https://www.mortality.org) (University of California, Berkeley, and Max Planck Institute for Demographic Research), are retrieved on demand by `scripts/fetch_hmd_multi.py`, and remain subject to the Human Mortality Database User Agreement.
