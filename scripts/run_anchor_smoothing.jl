#!/usr/bin/env julia
# Smoothed forecast anchors.
#
# Every anchored model (the three PDEs, Naive-Last and the three jump-off
# variants) starts its forecast from the observed curve in the jump-off year, and
# so inherits that year's sampling noise. This script compares nine starting
# curves: the raw curve, a three-year average, Whittaker-Henderson age smoothing
# at four strengths, and the two combined (see make_anchor in src/). The anchor
# only enters at forecast time, so each model is fitted once per split and all
# anchors are forecast from that fit.
#
#   validation: fit 1950-1990 (shooting windows 1950/60/70/80), anchor 1990, score 1991-2000
#   test:       fit 1950-2000 (default windows), anchor 2000, score 2001-2016
#
# Each model's anchor is selected on the validation split (summarise_results.py);
# the test rows with the raw anchor reproduce the committed benchmark metrics.
# Output: results/anchor_per_pop.csv, one row per split x model x anchor x population.
include(joinpath(@__DIR__, "..", "src", "MortalityWavePDE.jl"))
using .MortalityWavePDE
using Printf
using Random
using Statistics

const ROOT = normpath(joinpath(@__DIR__, ".."))
const RES_DIR = joinpath(ROOT, "results")
const ANCHORS = [("raw", :raw, 0.0), ("avg3", :avg3, 0.0),
                 ("wh1", :wh, 1.0), ("wh10", :wh, 10.0), ("wh100", :wh, 100.0), ("wh1000", :wh, 1000.0),
                 ("avg3_wh1", :avg3_wh, 1.0), ("avg3_wh10", :avg3_wh, 10.0), ("avg3_wh100", :avg3_wh, 100.0)]
const SPLITS = [
    (name="validation", train=1:41, anchor_k=41, t0=40.0, times=collect(41.0:50.0), score=42:51, t0_list=[1, 11, 21, 31]),
    (name="test", train=TRAIN_IDX, anchor_k=51, t0=50.0, times=collect(51.0:66.0), score=TEST_IDX, t0_list=SHOOT_T0),
]

Mf_raw, Mm_raw, Uf, Um = load_hmd_multi(joinpath(ROOT, "data", "hmd_21countries_0_99.csv"))

out_path = joinpath(RES_DIR, "anchor_per_pop.csv")
open(out_path, "w") do io
    println(io, "split,model,anchor,country,sex,log_rmse,e0_mae,a65_mae_pct,adult_inversions,rough_age_40_99,rough_age_h1,rough_age_h16")
end
function write_row(split, model, anchor, code, sex, Up, U_obs, M_obs)
    ev = evaluate_forecast(Up, U_obs, M_obs)
    A = Up[3:100, :]
    r40 = roughness(Up[41:100, :]; dims=1)
    r1 = roughness(A[:, 1:1]; dims=1)
    rH = roughness(A[:, end:end]; dims=1)
    open(out_path, "a") do io
        @printf(io, "%s,%s,%s,%s,%s,%.6f,%.6f,%.6f,%d,%.6e,%.6e,%.6e\n", split, model, anchor, code, sex,
                ev.log_rmse, ev.e0_mae, ev.a65_mae, ev.invs, r40, r1, rH)
    end
end

for sp in SPLITS
    h = length(sp.times)
    for (sex, M_all, U_all, seed) in (("Female", Mf_raw, Uf, 42), ("Male", Mm_raw, Um, 142))
        t_start = time()
        U_tr = U_all[:, sp.train, :]
        gl = fit_wave_global(U_tr; rng=MersenneTwister(seed), reg_nn=1e-4, reg_mult=1e-4, reg_D=1e-5,
                             adam_iters=120, lbfgs_iters=90, nn_scale=0.05, t0_list=sp.t0_list, H=SHOOT_H)
        ll = fit_li_lee(U_tr, h)
        anchors = Dict(lbl => hcat([make_anchor(U_all[:, :, c], M_all[:, :, c], sp.anchor_k, m; lambda=lam)
                                    for c in eachindex(COUNTRIES)]...) for (lbl, m, lam) in ANCHORS)
        gl_preds = Dict(lbl => gl.preds_fn(anchors[lbl], sp.t0, sp.times) for (lbl, _, _) in ANCHORS)
        for c in eachindex(COUNTRIES)
            code = COUNTRIES[c]
            U_obs = U_all[:, sp.score, c]
            M_obs = M_all[:, sp.score, c]
            U_c = U_all[:, sp.train, c]
            wc = fit_wave_const(U_c; reg_D=1e-5, t0_list=sp.t0_list, H=SHOOT_H)
            wu = fit_wave_ude(U_c; rng=MersenneTwister(42 + c), reg_nn=1e-4, reg_D=1e-5,
                              adam_iters=120, lbfgs_iters=90, nn_scale=0.05, t0_list=sp.t0_list, H=SHOOT_H)
            lc_f = fit_lee_carter(U_c, h)
            lc_r = fit_lee_carter(U_all[:, (sp.anchor_k - 25):sp.anchor_k, c], h) # last 26 years
            for (lbl, _, _) in ANCHORS
                a = anchors[lbl][:, c]
                write_row(sp.name, "Wave-PDE-Global", lbl, code, sex, gl_preds[lbl][:, :, c], U_obs, M_obs)
                write_row(sp.name, "Wave-PDE-Const", lbl, code, sex, wc.pred_fn(a, sp.t0, sp.times), U_obs, M_obs)
                write_row(sp.name, "Wave-PDE-UDE", lbl, code, sex, wu.pred_fn(a, sp.t0, sp.times), U_obs, M_obs)
                write_row(sp.name, "Naive-Last", lbl, code, sex, repeat(a, 1, h), U_obs, M_obs)
                write_row(sp.name, "LC-Full-JO", lbl, code, sex, jump_off(lc_f.pred, lc_f.fitted_last, a), U_obs, M_obs)
                write_row(sp.name, "LC-Recent-JO", lbl, code, sex, jump_off(lc_r.pred, lc_r.fitted_last, a), U_obs, M_obs)
                write_row(sp.name, "Li-Lee-JO", lbl, code, sex, jump_off(ll.preds[:, :, c], ll.fitted_last[:, c], a), U_obs, M_obs)
            end
        end
        @printf("%s %s done in %.0f s\n", sp.name, sex, time() - t_start); flush(stdout)
    end
end
println("ANCHOR_SMOOTHING_OK")
