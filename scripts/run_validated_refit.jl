#!/usr/bin/env julia
# Full holdout metrics for the validation-selected PDE configurations.
#
# Reads the configurations chosen by run_validation_split.jl from
# results/validation_selected.csv, refits them on 1950-2000 and writes the same
# per-population metrics as the benchmark to results/validation_per_pop.csv,
# under the model names "Wave-PDE-Global-Val" and "Wave-PDE-Const-Val".
include(joinpath(@__DIR__, "..", "src", "MortalityWavePDE.jl"))
using .MortalityWavePDE
using Printf
using Random

const ROOT = normpath(joinpath(@__DIR__, ".."))
const RES_DIR = joinpath(ROOT, "results")
const TEST_TIMES = collect(51.0:66.0)

Mf_raw, Mm_raw, Uf, Um = load_hmd_multi(joinpath(ROOT, "data", "hmd_21countries_0_99.csv"))

function selected_configs()
    out = Dict{String,Dict{String,Float64}}()
    for line in readlines(joinpath(RES_DIR, "validation_selected.csv"))[2:end]
        m = match(r"^([^,]+),[^,]+,\"([^\"]+)\"", line)
        cfg = Dict{String,Float64}()
        for kv in split(m.captures[2], ";")
            k, v = split(kv, "=")
            cfg[k] = parse(Float64, v)
        end
        out[m.captures[1]] = cfg
    end
    return out
end

cfgs = selected_configs()
g = cfgs["Wave-PDE-Global"]
k = cfgs["Wave-PDE-Const"]
lines = String[]
for (sex, M_raw_all, U_all, seed) in (("Female", Mf_raw, Uf, 42), ("Male", Mm_raw, Um, 142))
    t0 = time_ns()
    gl = fit_wave_global(U_all[:, TRAIN_IDX, :]; rng=MersenneTwister(seed), reg_nn=g["reg_nn"],
                         reg_mult=g["reg_mult"], reg_D=g["reg_D"],
                         adam_iters=round(Int, 120 * g["iters"]), lbfgs_iters=round(Int, 90 * g["iters"]),
                         nn_scale=0.05, adult_mask=sigmoid_mask(g["adult_c"], g["adult_w"]),
                         diff_mask=sigmoid_mask(g["diff_c"], 2.0), v_off=g["v_off"])
    ms_gl = (time_ns() - t0) / 1e6 / length(COUNTRIES)
    gp = gl.preds_fn(U_all[:, 51, :], 50.0, TEST_TIMES)
    for c in eachindex(COUNTRIES)
        code = COUNTRIES[c]
        U_te = U_all[:, TEST_IDX, c]
        M_te = M_raw_all[:, TEST_IDX, c]
        push!(lines, metrics_line(code, sex, "Wave-PDE-Global-Val", 5.0,
                                  evaluate_forecast(gp[:, :, c], U_te, M_te), ms_gl, gl.best_step))
        t1 = time_ns()
        wc = fit_wave_const(U_all[:, TRAIN_IDX, c]; reg_D=k["reg_D"],
                            adult_mask=sigmoid_mask(k["adult_c"], k["adult_w"]),
                            diff_mask=sigmoid_mask(k["diff_c"], 2.0))
        Up = wc.pred_fn(U_all[:, 51, c], 50.0, TEST_TIMES)
        push!(lines, metrics_line(code, sex, "Wave-PDE-Const-Val", 5.0, evaluate_forecast(Up, U_te, M_te),
                                  (time_ns() - t1) / 1e6, wc.best_step))
    end
    @printf("%s done\n", sex); flush(stdout)
end
header = readlines(joinpath(RES_DIR, "per_pop_metrics.csv"))[1]
open(joinpath(RES_DIR, "validation_per_pop.csv"), "w") do io
    println(io, header)
    foreach(l -> println(io, l), lines)
end
println("VALIDATED_REFIT_OK")
