# TODO — v2 Improvements

Improvements identified in the December 2026 review of the v1 working paper. They complement the existing *Known Limitations & v2 Roadmap* in the [README](README.md), which already covers the advection–drift collinearity, closed-loop symbolic verification, a Poisson likelihood with uncertainty quantification, and broader baselines such as CBD, APC and `LocalGLMnet`. Items are grouped by how much they could change the paper's conclusions.

## Could change the headline result

- [x] **Jump-off-anchored classical baselines.** Done (December 2026): `LC-Full-JO`, `LC-Recent-JO` and `Li-Lee-JO` (`scripts/run_jumpoff_baselines.jl`) start from the observed 2000 curve. Anchoring alone does not explain the PDE advantage: `Wave-PDE-Global` beats them on 41, 40 and 35 of 42 populations. Jump-off fixes `LC-Full`'s raw-rate blow-up (70.75 → 3.22) but worsens `LC-Recent` and `Li-Lee`, which carry the raw anchor's noise forward. A natural follow-up is to give all anchored models, PDEs included, the same smoothed anchor (see Smoothness).
- [x] **A proper validation split.** Done (December 2026): `scripts/run_validation_split.jl` re-selects the PDE settings on 1950–1990 → 1991–2000 (Section 6.4). The selected `Wave-PDE-Global` (twice the iterations) beats the published configuration on 28/42 populations and improves $e_0$ and $a_{65}$ errors; the published results are not a holdout-tuning artefact. Still open: `Wave-PDE-UDE` was not tuned (about ten minutes per configuration), and the baselines (including the `LC-Recent` window and the Richman adaptations' sizes) kept their development settings.
- [x] **Sensitivity analysis for hand-set structure.** Mostly done: the one-at-a-time validation search (Table 8) covers the masks, the wave-speed prior, regularisation and iteration budgets, and every single change moves the validation error by under 3%. Not yet varied: the velocity clamp (`min(…, 1.0)`) and the sink prior.

## Framing and claims

- [ ] **Reframe the headline.** The paper's own tests show `Wave-PDE-Global` statistically tied with `Li-Lee` ($p_{W,\mathrm{Holm}} = 0.227$) and indistinguishable from `Wave-PDE-Const` and `Wave-PDE-UDE` ($p = 1.0$). `Wave-PDE-Const` also has the best mean log-RMSE and raw-rate MSE. The defensible headline is that the PDE family reaches parity with `Li-Lee` using roughly 40× fewer parameters while halving $e_0$ and $a_{65}$ errors, not that the global model "attains the lowest" error.
- [ ] **Soften the STLSQ "exact law" claim.** An $R^2 = 1.000$ quadratic fitted to the output of a smooth 2→4→2 `tanh` network, using a four-term library, mostly shows that the network is smooth. It does not uncover a law of mortality. Reword the abstract and Section 7 accordingly, or support the claim with the closed-loop and multi-seed checks in README item 2.
- [ ] **Fix the e0-bias ranking claim.** Section 6.1 says the three PDEs "occupy the top three ranks on ... $e_0$ bias", but `MP-EmbedNet` ($-0.21$) has a smaller bias than `Wave-PDE-Const` ($-0.60$).
- [ ] **Tone down promotional prose.** Replace phrases such as "proving why", "visually unmistakable", "decisive margins", "vastly outperforms" and "explodes" with neutral statements of the numbers.

## Smoothness

Roughness is now reported in the paper (Section 6.3, Table 7, Figures 3–4) and in `results/smoothness_summary.csv`. These items follow from those results; none has been attempted yet.

- [ ] **Anchor-year noise at short horizons.** Every PDE forecast starts from the raw year-2000 curve, so at $h = 1$ its age profiles keep 28–33% of the observed roughness, four to five times `Li-Lee` (6.5%). Zero-death cells make this acute for small populations: Ireland Male's floored ages 8 and 13 ($\ln 10^{-6} = -13.8$) start 2001 near $-12$ and take most of the horizon to diffuse away. Try anchoring on a smoothed or pooled curve (a multi-year average, or a P-spline fit of the last few years) and measure the effect on both short-horizon accuracy and roughness. An exposure-weighted Poisson likelihood (README item 3) would also remove the $10^{-6}$ floor that creates these spikes.
- [ ] **Check that diffusion does not over-smooth at long horizons.** By $h = 16$ the PDE profiles fall to 0.3% of observed roughness, close to the over-smoothed `BlackBox-MLP`. Figure 3 suggests the young-adult hump and adult slope survive, but this should be tested directly, for example by comparing the hump's height and location in forecasts and observations.
- [ ] **Use a smoothed reference for roughness.** Ratios to the raw observed surface mix sampling noise with genuine structure. Reporting roughness relative to a smoothed observed surface (P-spline or 2D kernel) would separate "smoother than the noise" from "smoother than reality".

## Reproducibility

- [ ] **Unscripted verification rows.** Two rows of the verification table (RK4 at $\Delta t = 0.50$ versus `Tsit5`, and the block-separable `grad_g!` check) come from one-off runs that no committed script reproduces. Add them to `scripts/verify_and_synthetic.jl` so that they are written to `results/verification_summary.csv` and checked in CI.
- [ ] **Remaining overfull lines in the manuscript.** 14 source lines still run into the margin, up to about 62 pt (the worst are in the Methods text around source lines 200 and 224, then lines 115, 257, 302 and 367). None is in the abstract or the new smoothness section.
- [ ] **Generated-results guard.** CI checks that the summary CSVs are reproducible from `per_pop_metrics.csv`, but not that `per_pop_metrics.csv` itself is reproducible from the code. A scheduled full-benchmark job, or a cheaper subset run, would catch stale results like the synthetic-twin numbers corrected in December 2026.
