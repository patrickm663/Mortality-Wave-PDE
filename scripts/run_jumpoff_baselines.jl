#!/usr/bin/env julia
# Jump-off-anchored classical baselines (Lee & Miller 2001).
#
# Every PDE forecast starts from the observed year-2000 curve, whereas LC-Full,
# LC-Recent and Li-Lee start from their own fitted curve in 2000. This script
# refits those three models (cheap SVD fits), shifts each forecast so that it
# starts from the observed 2000 curve while keeping the model's projected change,
# and merges the three "-JO" variants into the canonical result CSVs, like
# run_richman_baselines.jl does. Run it after run_hmd_benchmark.jl.
include(joinpath(@__DIR__, "..", "src", "MortalityWavePDE.jl"))
using .MortalityWavePDE
using Printf
using Statistics

const ROOT = normpath(joinpath(@__DIR__, ".."))
const DATA_DIR = joinpath(ROOT, "data")
const RES_DIR = joinpath(ROOT, "results")
const N_C = length(COUNTRIES)
const H_FCST = length(TEST_IDX) # 16 (2001..2016)
const JUMP_OFF_IDX = last(TRAIN_IDX) # year 2000
const AGE_BANDS = [("0-19", 1:20), ("20-39", 21:40), ("40-64", 41:65), ("65-84", 66:85), ("85-99", 86:100)]
const CASE_STUDIES = Set([("JPN", "Female"), ("USA", "Male"), ("IRL", "Male"), ("BGR", "Male")])
const JO_MODELS = ["LC-Full-JO", "LC-Recent-JO", "Li-Lee-JO"]

Mf_raw, Mm_raw, Uf, Um = load_hmd_multi(joinpath(DATA_DIR, "hmd_21countries_0_99.csv"))

metric_lines = String[]
case_lines = String[]
smooth_lines = String[]
curve_lines = String[]
band_sse_u = Dict((b[1], m) => 0.0 for b in AGE_BANDS, m in JO_MODELS)
band_sse_m = Dict((b[1], m) => 0.0 for b in AGE_BANDS, m in JO_MODELS)
band_bias_u = Dict((b[1], m) => 0.0 for b in AGE_BANDS, m in JO_MODELS)
band_cnt = Dict((b[1], m) => 0 for b in AGE_BANDS, m in JO_MODELS)

for (sex, M_raw_all, U_all) in (("Female", Mf_raw, Uf), ("Male", Mm_raw, Um))
    t0 = time_ns()
    ll = fit_li_lee(U_all[:, TRAIN_IDX, :], H_FCST)
    ms_ll = (time_ns() - t0) / 1e6 / N_C
    for c in 1:N_C
        code = COUNTRIES[c]
        U_te = U_all[:, TEST_IDX, c]
        M_te_raw = M_raw_all[:, TEST_IDX, c]
        u_anc = U_all[:, JUMP_OFF_IDX, c]

        t0 = time_ns()
        lc_f = fit_lee_carter(U_all[:, TRAIN_IDX, c], H_FCST)
        pred_lcf = jump_off(lc_f.pred, lc_f.fitted_last, u_anc)
        ms_lcf = (time_ns() - t0) / 1e6
        t0 = time_ns()
        lc_r = fit_lee_carter(U_all[:, 26:51, c], H_FCST) # 1975..2000
        pred_lcr = jump_off(lc_r.pred, lc_r.fitted_last, u_anc)
        ms_lcr = (time_ns() - t0) / 1e6
        pred_ll = jump_off(ll.preds[:, :, c], ll.fitted_last[:, c], u_anc)

        is_case = (code, sex) in CASE_STUDIES
        for (mname, npe, Up, rtms) in (("LC-Full-JO", 202.0, pred_lcf, ms_lcf),
                                       ("LC-Recent-JO", 202.0, pred_lcr, ms_lcr),
                                       ("Li-Lee-JO", 211.6, pred_ll, ms_ll))
            ev = evaluate_forecast(Up, U_te, M_te_raw)
            push!(metric_lines, metrics_line(code, sex, mname, npe, ev, rtms, 1))
            push!(smooth_lines, smoothness_line(code, sex, mname, Up))
            if is_case
                append!(curve_lines, age_curve_lines(code, sex, mname, Up))
                for h in 1:H_FCST
                    push!(case_lines, @sprintf("%s,%s,%d,%s,%.6f,%.6f,%.6f,%.6f", code, sex, 2000 + h,
                                               mname, ev.obs_e0[h], ev.e0_pred[h], ev.obs_a65[h], ev.a65_pred[h]))
                end
            end
            for (blbl, brng) in AGE_BANDS
                band_sse_u[(blbl, mname)] += sum(abs2, ev.log_err[brng, :])
                band_sse_m[(blbl, mname)] += sum(abs2, ev.Mp[brng, :] .- M_te_raw[brng, :])
                band_bias_u[(blbl, mname)] += sum(ev.log_err[brng, :])
                band_cnt[(blbl, mname)] += length(brng) * H_FCST
            end
        end
    end
end

band_lines = String[]
for (blbl, _) in AGE_BANDS, mname in JO_MODELS
    n = band_cnt[(blbl, mname)]
    push!(band_lines, @sprintf("%s,%s,%d,%.6f,%.6f,%.6f", blbl, mname, n,
                               sqrt(band_sse_u[(blbl, mname)] / n), 1e4 * band_sse_m[(blbl, mname)] / n,
                               band_bias_u[(blbl, mname)] / n))
end

drop = Set(JO_MODELS)
merge_csv(joinpath(RES_DIR, "per_pop_metrics.csv"), 3, drop, metric_lines)
merge_csv(joinpath(RES_DIR, "case_study_curves.csv"), 4, drop, case_lines)
merge_csv(joinpath(RES_DIR, "age_band_metrics.csv"), 2, drop, band_lines)
merge_csv(joinpath(RES_DIR, "smoothness_metrics.csv"), 3, drop, smooth_lines; header=SMOOTHNESS_HEADER)
merge_csv(joinpath(RES_DIR, "forecast_age_curves.csv"), 4, drop, curve_lines; header=AGE_CURVE_HEADER)

for mname in JO_MODELS
    rows = [split(l, ",") for l in metric_lines if split(l, ",")[3] == mname]
    @printf("%-13s median log-RMSE %.4f | mean RW %.2f | adult inversions %d\n", mname,
            median(parse.(Float64, getindex.(rows, 5))), mean(parse.(Float64, getindex.(rows, 6))),
            sum(parse.(Int, getindex.(rows, 14))))
end
println("JUMPOFF_BASELINES_OK")
