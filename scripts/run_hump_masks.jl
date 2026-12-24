#!/usr/bin/env julia
# Hump-preserving gating masks.
#
# Section 6.7 found that the PDE forecasts understate the male young-adult
# accident hump at long horizons. Two mechanisms act on ages 16-30: the adult
# advection mask (centre 30, width 6) is still at 16-50% strength there, and age
# diffusion runs at full strength from about age 10. This script compares mask
# variants that switch advection off below the hump and/or put a dip in the
# diffusion mask across it, for Wave-PDE-Global and Wave-PDE-Const:
#
#   validation: fit 1950-1990, forecast 1991-2000 from 1990, observed hump from a
#               trailing 1998-2000 average (no holdout year is used)
#   test:       fit 1950-2000, forecast 2001-2016 from 2000, observed hump from 2014-2016
#
# The variant is selected on validation in summarise_results.py.
# Output: results/hump_masks_per_pop.csv
include(joinpath(@__DIR__, "..", "src", "MortalityWavePDE.jl"))
using .MortalityWavePDE
using Printf
using Random

const ROOT = normpath(joinpath(@__DIR__, ".."))
dip_mask(depth) = sigmoid_mask(5.0, 2.0) .* (1 .- depth .* exp.(-((Float64.(AGES) .- 25.0) ./ 7.0) .^ 2))
const VARIANTS = [
    ("default", sigmoid_mask(30.0, 6.0), sigmoid_mask(5.0, 2.0)),
    ("A", sigmoid_mask(38.0, 3.0), sigmoid_mask(5.0, 2.0)),
    ("D", sigmoid_mask(30.0, 6.0), dip_mask(0.9)),
    ("AD9", sigmoid_mask(38.0, 3.0), dip_mask(0.9)),
    ("AD5", sigmoid_mask(38.0, 3.0), dip_mask(0.5)),
    ("A35D9", sigmoid_mask(35.0, 3.0), dip_mask(0.9)),
]
const SPLITS = [
    (name="validation", train=1:41, anchor_k=41, t0=40.0, times=collect(41.0:50.0), score=42:51, t0_list=[1, 11, 21, 31]),
    (name="test", train=TRAIN_IDX, anchor_k=51, t0=50.0, times=collect(51.0:66.0), score=TEST_IDX, t0_list=SHOOT_T0),
]
@assert VARIANTS[1][2] == W_ADULT && VARIANTS[1][3] == W_DIFF "default variant must equal the published masks"

Mf_raw, Mm_raw, Uf, Um = load_hmd_multi(joinpath(ROOT, "data", "hmd_21countries_0_99.csv"))
out = joinpath(ROOT, "results", "hump_masks_per_pop.csv")
open(io -> println(io, "split,variant,model,country,sex,log_rmse,e0_mae,a65_mae_pct,hump_excess,obs_hump_excess,peak_age,obs_peak_age,adult_slope,obs_adult_slope,rough_age_end,rough_age_40_99"), out, "w")

for sp in SPLITS, (vname, wa, wd) in VARIANTS
    t0 = time()
    for (sex, M_all, U_all, seed) in (("Female", Mf_raw, Uf, 42), ("Male", Mm_raw, Um, 142))
        gl = fit_wave_global(U_all[:, sp.train, :]; rng=MersenneTwister(seed), reg_nn=1e-4, reg_mult=1e-4, reg_D=1e-5,
                             adam_iters=120, lbfgs_iters=90, nn_scale=0.05, t0_list=sp.t0_list, H=SHOOT_H,
                             adult_mask=wa, diff_mask=wd)
        gp = gl.preds_fn(U_all[:, sp.anchor_k, :], sp.t0, sp.times)
        for c in eachindex(COUNTRIES)
            U, M = U_all[:, :, c], M_all[:, :, c]
            wc = fit_wave_const(U[:, sp.train]; reg_D=1e-5, t0_list=sp.t0_list, H=SHOOT_H, adult_mask=wa, diff_mask=wd)
            j_end = last(sp.score)
            o = observed_age_shape(U, M, j_end; trailing=(sp.name == "validation"))
            for (model, P) in (("Wave-PDE-Global", gp[:, :, c]), ("Wave-PDE-Const", wc.pred_fn(U[:, sp.anchor_k], sp.t0, sp.times)))
                ev = evaluate_forecast(P, U[:, sp.score], M[:, sp.score])
                s = age_shape(smooth_curve(P[:, end], ones(N_X)))
                open(out, "a") do io
                    @printf(io, "%s,%s,%s,%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%d,%.6f,%.6f,%.6e,%.6e\n", sp.name, vname, model,
                            COUNTRIES[c], sex, ev.log_rmse, ev.e0_mae, ev.a65_mae, s.excess, o.excess, s.peak_age, o.peak_age,
                            s.slope, o.slope, roughness(P[3:100, end:end]; dims=1), roughness(P[41:100, :]; dims=1))
                end
            end
        end
    end
    @printf("%s %s done in %.0f s\n", sp.name, vname, time() - t0); flush(stdout)
end
println("HUMP_MASKS_OK")
