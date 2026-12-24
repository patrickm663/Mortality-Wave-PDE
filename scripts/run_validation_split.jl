#!/usr/bin/env julia
# Validation-split tuning of the PDE settings.
#
# The PDE masks, priors, regularisation weights and iteration budgets were set
# during development that could see the 2001-2016 holdout. This script re-selects
# them without touching the holdout: fit on 1950-1990 (shooting windows starting
# 1950, 1960, 1970, 1980; H = 10), forecast 1991-2000 from the observed 1990
# curve, and score the median log-RMSE over all 42 populations. Each setting is
# varied one at a time around the default (which doubles as a sensitivity
# analysis), then the per-setting winners are combined. The configuration with
# the lowest median validation error is refitted on 1950-2000 and evaluated once
# on 2001-2016.
#
# Outputs: results/validation_grid.csv (one row per model x configuration) and
# results/validation_selected.csv (selected configuration and its holdout score).
include(joinpath(@__DIR__, "..", "src", "MortalityWavePDE.jl"))
using .MortalityWavePDE
using Printf
using Random
using Statistics

const ROOT = normpath(joinpath(@__DIR__, ".."))
const RES_DIR = joinpath(ROOT, "results")
const VAL_TRAIN = 1:41            # 1950..1990
const VAL_IDX = 42:51             # 1991..2000
const VAL_T0 = [1, 11, 21, 31]    # shooting windows 1950, 1960, 1970, 1980 (H = 10 -> 1990)
const VAL_TIMES = collect(41.0:50.0)
const TEST_TIMES = collect(51.0:66.0)

Mf_raw, Mm_raw, Uf, Um = load_hmd_multi(joinpath(ROOT, "data", "hmd_21countries_0_99.csv"))
const SEXES = (("Female", Mf_raw, Uf, 42), ("Male", Mm_raw, Um, 142))

# ---------------------------------------------------------------- configurations
const GLOBAL_DEFAULT = (reg_nn=1e-4, reg_mult=1e-4, reg_D=1e-5, adult_c=30.0, adult_w=6.0,
                        diff_c=5.0, v_off=-1.40, iters=1.0)
const GLOBAL_GRID = [
    (:reg_nn, [1e-5, 1e-3]), (:reg_mult, [1e-5, 1e-3]),
    (:adult_c, [25.0, 35.0]), (:adult_w, [4.0, 8.0]), (:diff_c, [3.0, 8.0]),
    (:v_off, [-1.90, -0.90]), (:iters, [0.5, 2.0]),
]
const CONST_DEFAULT = (reg_D=1e-5, adult_c=30.0, adult_w=6.0, diff_c=5.0)
const CONST_GRID = [
    (:reg_D, [1e-6, 1e-4]), (:adult_c, [25.0, 35.0]), (:adult_w, [4.0, 8.0]), (:diff_c, [3.0, 8.0]),
]

# ---------------------------------------------------------------- fitting
log_rmse(A, B) = sqrt(mean(abs2, A .- B))

function global_preds(cfg, U_tr, U_anchor, t0, times, seed; t0_list)
    gl = fit_wave_global(U_tr; rng=MersenneTwister(seed), reg_nn=cfg.reg_nn, reg_mult=cfg.reg_mult,
                         reg_D=cfg.reg_D, adam_iters=round(Int, 120 * cfg.iters),
                         lbfgs_iters=round(Int, 90 * cfg.iters), nn_scale=0.05,
                         t0_list=t0_list, H=SHOOT_H,
                         adult_mask=sigmoid_mask(cfg.adult_c, cfg.adult_w),
                         diff_mask=sigmoid_mask(cfg.diff_c, 2.0), v_off=cfg.v_off)
    return gl.preds_fn(U_anchor, t0, times)
end

function const_pred(cfg, U_tr_c, u_anchor, t0, times; t0_list)
    wc = fit_wave_const(U_tr_c; reg_D=cfg.reg_D, t0_list=t0_list, H=SHOOT_H,
                        adult_mask=sigmoid_mask(cfg.adult_c, cfg.adult_w),
                        diff_mask=sigmoid_mask(cfg.diff_c, 2.0))
    return wc.pred_fn(u_anchor, t0, times)
end

"Per-population validation log-RMSE (42 values) for one configuration."
function validate(model::Symbol, cfg)
    errs = Float64[]
    for (_, _, U, seed) in SEXES
        if model === :global
            P = global_preds(cfg, U[:, VAL_TRAIN, :], U[:, 41, :], 40.0, VAL_TIMES, seed; t0_list=VAL_T0)
            for c in eachindex(COUNTRIES)
                push!(errs, log_rmse(P[:, :, c], U[:, VAL_IDX, c]))
            end
        else
            for c in eachindex(COUNTRIES)
                P = const_pred(cfg, U[:, VAL_TRAIN, c], U[:, 41, c], 40.0, VAL_TIMES; t0_list=VAL_T0)
                push!(errs, log_rmse(P, U[:, VAL_IDX, c]))
            end
        end
    end
    return errs
end

# ---------------------------------------------------------------- search
grid_path = joinpath(RES_DIR, "validation_grid.csv")
open(grid_path, "w") do io
    println(io, "model,config,setting,value,median_val_log_rmse,mean_val_log_rmse,n_pops")
end
function record(model_name, config, setting, value, errs)
    open(grid_path, "a") do io
        @printf(io, "%s,%s,%s,%s,%.6f,%.6f,%d\n", model_name, config, setting, string(value),
                median(errs), mean(errs), length(errs))
    end
    @printf("  %-16s %-22s median=%.5f mean=%.5f\n", model_name, config, median(errs), mean(errs))
    flush(stdout)
end

function search(model::Symbol, model_name, default, grid)
    println("\n=== $model_name: one-at-a-time search on 1950-1990 -> 1991-2000 ==="); flush(stdout)
    results = Dict{Any,Float64}()
    e0 = validate(model, default)
    record(model_name, "default", "default", "", e0)
    results[default] = median(e0)
    best_value = Dict{Symbol,Any}()
    for (setting, values) in grid
        best_med, best_v = results[default], getfield(default, setting)
        for v in values
            cfg = merge(default, NamedTuple{(setting,)}((v,)))
            errs = validate(model, cfg)
            record(model_name, "$(setting)=$(v)", string(setting), v, errs)
            results[cfg] = median(errs)
            if median(errs) < best_med
                best_med, best_v = median(errs), v
            end
        end
        best_value[setting] = best_v
    end
    combined = default
    for (setting, v) in best_value
        combined = merge(combined, NamedTuple{(setting,)}((v,)))
    end
    if !haskey(results, combined)
        errs = validate(model, combined)
        record(model_name, "combined", "combined", "", errs)
        results[combined] = median(errs)
    end
    best_cfg = default
    for (cfg, m) in results
        if m < results[best_cfg]
            best_cfg = cfg
        end
    end
    return best_cfg, results[best_cfg], results[default]
end

g_best, g_med, g_def = search(:global, "Wave-PDE-Global", GLOBAL_DEFAULT, GLOBAL_GRID)
c_best, c_med, c_def = search(:const, "Wave-PDE-Const", CONST_DEFAULT, CONST_GRID)

# ---------------------------------------------------------------- refit selected on 1950-2000, score 2001-2016
println("\n=== Refit selected configurations on 1950-2000; evaluate once on 2001-2016 ==="); flush(stdout)
cfg_string(cfg) = join(["$(k)=$(getfield(cfg, k))" for k in keys(cfg)], ";")
sel_path = joinpath(RES_DIR, "validation_selected.csv")
open(sel_path, "w") do io
    println(io, "model,selected_is_default,config,median_val_default,median_val_selected,median_test_log_rmse,mean_test_log_rmse")
    for (model, name, cfg, def, med_sel, med_def) in ((:global, "Wave-PDE-Global", g_best, GLOBAL_DEFAULT, g_med, g_def),
                                                     (:const, "Wave-PDE-Const", c_best, CONST_DEFAULT, c_med, c_def))
        test_errs = Float64[]
        for (_, _, U, seed) in SEXES
            if model === :global
                P = global_preds(cfg, U[:, TRAIN_IDX, :], U[:, 51, :], 50.0, TEST_TIMES, seed; t0_list=SHOOT_T0)
                for c in eachindex(COUNTRIES)
                    push!(test_errs, log_rmse(P[:, :, c], U[:, TEST_IDX, c]))
                end
            else
                for c in eachindex(COUNTRIES)
                    P = const_pred(cfg, U[:, TRAIN_IDX, c], U[:, 51, c], 50.0, TEST_TIMES; t0_list=SHOOT_T0)
                    push!(test_errs, log_rmse(P, U[:, TEST_IDX, c]))
                end
            end
        end
        @printf(io, "%s,%s,\"%s\",%.6f,%.6f,%.6f,%.6f\n", name, cfg == def, cfg_string(cfg), med_def, med_sel,
                median(test_errs), mean(test_errs))
        @printf("  %-16s selected default=%s | val median %.5f (default %.5f) | test median %.4f\n",
                name, cfg == def, med_sel, med_def, median(test_errs))
        flush(stdout)
    end
end
println("VALIDATION_SPLIT_OK")
