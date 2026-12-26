# Research roadmap

[Part I](papers/part1_forecasting.pdf) covers forecasting. Its [supplement](papers/part1_supplement.pdf) contains the detailed sensitivity analyses and exploratory actuarial work. [Part II](papers/part2_equations.pdf) covers equation discovery. Section and table numbers in the December 2026 review notes refer to the original combined manuscript.

## Next priority — recovery of the neural corrections

Keep the fitted UDE fixed. Compare candidate expressions directly with its velocity and reaction outputs, then substitute them separately and jointly and measure the change in the integrated paths. Evaluate accuracy against observed mortality separately.

- [x] Compare [symbolic search](experiments/ude_recovery/README.md) and sparse cubics across 126 fits. The [recovery results](results/ude_recovery_summary.csv) show larger path departures for reaction substitution.
- [ ] Test a common set of basis functions for the two outputs, mirroring the network's shared hidden layer.

- [x] **Replace both UDE corrections.** [Joint substitution and direct refitting](results/ude_summary.csv) each raised median forecast log-RMSE relative to the neural UDE at all three starts. Only 5 of 42 populations retained the same [sets of terms](results/ude_stability.csv) for both corrections across starts.
- [x] **Select equations by training trajectory error.** [Scoring 12,600 candidate pairs](results/trajectory_grid.csv) reduced training error under both matched and unrestricted searches. Every [paired country bootstrap interval](results/trajectory_summary.csv) comparing either search with the original field selection included zero. At the third start, unrestricted selection improved 19 forecasts, worsened 18 and tied five.

### Proposed experiment

- [ ] **Define the candidate library.** Add Gompertz-type exponentials for adult ages, logistic transitions and Gaussian profiles for the young-adult hump. Test each family separately before combining them. Retain the existing time transformation. Record the centres, widths and slopes, and count any fitted shape parameters.
- [ ] **Choose the specification using earlier years.** Train the UDE and derive candidate equations on 1950–1990 alone. Use 1991–2000 to select the library, sparsity rule and complexity budget. Freeze those choices before refitting through 2000. The [saved UDE fits](results/ude_fits.csv) already use 1991–2000 and are unsuitable for that validation step.
- [ ] **Check recovery and numerical accuracy.** Recover known terms from synthetic fields with irrelevant candidates present. Check for nearly redundant functions, record velocity cap frequencies and compare integrated forecasts under tighter tolerances and independent RK4 integration.
- [ ] **Run the closed-loop comparison.** Across 42 populations and the same three starts, replace velocity alone, reaction alone and both together. Refit the selected equations from fresh coefficients. Compare with the matched-size cubic, neural UDE and five-parameter mechanistic PDE on 2001–2016. Keep this evaluation explicitly retrospective.
- [ ] **Assess predictive value and stability separately.** Report paired log-RMSE differences with country bootstrap intervals, wins and ties, period life expectancy and annuity errors, and term agreement across starts by sex. Check whether Gaussian terms reduce the male hump error at year 16. Publish the equations, individual scores and reproducible summaries even if the richer library gives no consistent gain.

The pooled model remains a separate question. Its [velocity experiment](results/field_summary.csv) retained the neural reaction field.

## Could change the headline result

- [x] **Jump-off-anchored classical baselines.** Done (December 2026): `LC-Full-JO`, `LC-Recent-JO` and `Li-Lee-JO` (`scripts/run_jumpoff_baselines.jl`) start from the observed 2000 curve. Anchoring alone does not explain the PDE advantage: `Wave-PDE-Global` beats them on 41, 40 and 35 of 42 populations. Jump-off fixes `LC-Full`'s raw-rate blow-up (70.75 → 3.22) but worsens `LC-Recent` and `Li-Lee`, which carry the raw anchor's noise forward. A natural follow-up is to give all anchored models, PDEs included, the same smoothed anchor (see Smoothness).
- [x] **A proper validation split.** Done (December 2026): `scripts/run_validation_split.jl` re-selects the PDE settings on 1950–1990 → 1991–2000 (Section 6.4). The selected `Wave-PDE-Global` (twice the iterations) beats the published configuration on 28/42 populations and improves $e_0$ and $a_{65}$ errors; this is a retrospective sensitivity check. Still open: `Wave-PDE-UDE` was not tuned (about ten minutes per configuration), and the baselines (including the `LC-Recent` window and the Richman adaptations' sizes) kept their development settings.
- [x] **Sensitivity analysis for hand-set structure.** Mostly done: the one-at-a-time validation search (Table 8) covers the masks, the wave-speed prior, regularisation and iteration budgets, and every single change moves the validation error by at most 4.2%. Not yet varied: the velocity clamp (`min(…, 1.0)`) and the sink prior.

## Framing and claims

- [x] **Reframe the headline.** The paper now reports paired country bootstrap intervals and qualifies the comparison against smoothed Li-Lee.
- [x] **Soften the STLSQ "exact law" claim.** Done: the abstract, the global transport section and Figure 5 now call the quadratics a compact description of the fitted field and explain why $R^2 = 1.000$ is expected. In [closed-loop forecasts](results/field_summary.csv), the quadratic velocity increased median log-RMSE relative to the matched neural refit at all three starting points. Both models retained the neural reaction term.
- [x] **Fix the e0-bias ranking claim.** Done: Section 6.1 now says only `Wave-PDE-Global` leads on $e_0$ bias.
- [x] **Tone down promotional prose.** Done: neutral wording throughout; causal readings of the wave field are now "consistent with".

## Smoothness

Roughness is now reported in the paper (Section 6.3, Table 7, Figures 3–4) and in `results/smoothness_summary.csv`. The first four follow-up studies are complete. The age-dependent sink and the choice of roughness reference remain open.

- [x] **Anchor-year noise at short horizons.** Done (December 2026): `scripts/run_anchor_smoothing.jl` (Section 6.5). Validation-selected smoothed anchors remove the inherited noise from the PDE forecasts without changing their accuracy, and bring the jump-off factor models closer to `Wave-PDE-Global` on log-RMSE while still trailing on $e_0$ and $a_{65}$.
- [x] **Select anchors on more than log-RMSE.** Done (December 2026): a composite validation score (log-RMSE, $e_0$, $a_{65}$) alone still picks lagged averages for the PDEs, because the lag helps on the 1991–2000 validation decade and hurts after 2000; excluding lagged anchors by construction and selecting among lag-free ones improves every anchored model without changing $e_0$ or $a_{65}$ (Section 6.5, Table 11). A trend-adjusted multi-year anchor, which would also average out noise across years, remains untested.
- [x] **Check that diffusion does not over-smooth at long horizons.** Done (December 2026): `scripts/run_shape_check.jl` (Section 6.7). Diffusion does not erase age structure, but all three PDEs understate the male accident hump by about 0.17 log units at $h = 16$ and shift its peak a year older; the female hump is preserved by the pooled and UDE fits, and `Wave-PDE-Global` flattens the adult slope by 4–5%. Absolute hump errors are no larger than `Li-Lee`'s or `Naive-Last`'s.
- [x] **Hump-preserving gating masks.** Done (December 2026): `scripts/run_hump_masks.jl` (Section 6.8). Alternative masks remove the hump-peak drift and trim the male bias but do not significantly improve the hump error; the default masks are kept.
- [ ] **Reaction terms and the male hump.** Test the age-dependent sink. A common additive drift cancels from the hump excess at fixed parameters.
- [ ] **Use a smoothed reference for roughness.** Ratios to the raw observed surface mix sampling noise with genuine structure. Reporting roughness relative to a smoothed observed surface (P-spline or 2D kernel) would separate "smoother than the noise" from "smoother than reality".

## Reproducibility

- [x] **Unscripted verification rows.** Done: `scripts/verify_and_synthetic.jl` now computes RK4 at $\Delta t = 0.50$ (reproduces the table's $4.85 \times 10^{-10}$) and the block-separable `grad_g!` check, whose current value ($1.19 \times 10^{-10}$, matching the full ForwardDiff gradient) replaces the stale $9.05 \times 10^{-10}$ in Table 2. Both rows are written to `results/verification_summary.csv` and asserted in CI.
- [x] **Remaining overfull lines in the manuscript.** Done: a preamble `\emergencystretch` and ragged-right, slightly wider taxonomy-table columns leave zero overfull lines (underfull warnings fell from 62 to 10).
- [x] **Generated-results guard.** Done: the `reproduce-results` CI job downloads the HMD tables, checks `data/hmd_cohort_summary.csv` is unchanged, and re-fits 9 of the 13 models (`scripts/check_reproducibility.jl`), comparing every per-population metric with the committed results. The slow models (`Wave-PDE-UDE`, `BlackBox-MLP`, the Richman adaptations) are still checked only by rerunning the full benchmark scripts.
- [x] **Optimiser variability of the pooled fit.** Done (December 2026): `scripts/run_multistart_global.jl` refits `Wave-PDE-Global` from 20 seeds per sex (Section 6.6). Both sexes vary at the population level (the female fit more than the male), the published seeds are typical, and the conclusions against `Li-Lee` hold for every seed; the published median (0.2513) is on the favourable side of the seed range (0.2500–0.2642). Training loss does not predict holdout accuracy. Decided (December 2026): keep the published-seed fit as the main `Wave-PDE-Global` result and report the less seed-dependent ensemble as a robustness check.

## Proposed Part III — Actuarial valuation and longevity risk

The historical annuity bands and 2050 scenario in the Part I supplement provide a starting point. A separate paper would need to assess calibration across more forecast origins and propagate uncertainty in mortality trends and fitted parameters into cohort valuations. The current country ranges describe differences between populations and cannot serve as prediction intervals.
