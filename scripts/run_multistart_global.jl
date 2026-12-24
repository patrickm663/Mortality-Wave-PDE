#!/usr/bin/env julia
# Multi-start fits of Wave-PDE-Global.
#
# The pooled fit's only random ingredient is the initial shared-network weights
# (country scalars start at neutral values). The published fits use seeds 42
# (Female) and 142 (Male); CI found that the male fit reaches a slightly
# different optimum on another machine. This script refits each sex from 20
# seeds (the published one plus 19 others) with the published settings, and
# records each fit's final training loss and full holdout metrics per
# population. It also scores the ensemble that averages all 20 fits' log-rate
# forecasts. Selection rules (best training loss, ensemble) are applied in
# summarise_results.py and never look at the holdout.
#
# Outputs: results/multistart_fits.csv (sex, seed, training loss, best step)
#          results/multistart_per_pop.csv (sex, seed or "ensemble", population metrics)
include(joinpath(@__DIR__, "..", "src", "MortalityWavePDE.jl"))
using .MortalityWavePDE
using Printf
using Random
using Statistics

const ROOT = normpath(joinpath(@__DIR__, ".."))
const RES_DIR = joinpath(ROOT, "results")
const T_FCST = collect(51.0:66.0)
const N_EXTRA = parse(Int, get(ENV, "MULTISTART_N_EXTRA", "19"))

Mf_raw, Mm_raw, Uf, Um = load_hmd_multi(joinpath(ROOT, "data", "hmd_21countries_0_99.csv"))

fits_path = joinpath(RES_DIR, "multistart_fits.csv")
pop_path = joinpath(RES_DIR, "multistart_per_pop.csv")
open(io -> println(io, "sex,seed,published,train_loss,initial_loss,best_step"), fits_path, "w")
open(io -> println(io, "sex,seed,country,log_rmse,e0_mae,a65_mae_pct,adult_inversions"), pop_path, "w")

function write_pop_rows(sex, seed_label, preds, U_all, M_all)
    open(pop_path, "a") do io
        for c in eachindex(COUNTRIES)
            ev = evaluate_forecast(preds[:, :, c], U_all[:, TEST_IDX, c], M_all[:, TEST_IDX, c])
            @printf(io, "%s,%s,%s,%.6f,%.6f,%.6f,%d\n", sex, seed_label, COUNTRIES[c],
                    ev.log_rmse, ev.e0_mae, ev.a65_mae, ev.invs)
        end
    end
end

for (sex, M_all, U_all, published) in (("Female", Mf_raw, Uf, 42), ("Male", Mm_raw, Um, 142))
    seeds = vcat(published, [10_000 + 37 * k + (sex == "Male" ? 1 : 0) for k in 1:N_EXTRA])
    sum_preds = zeros(N_X, length(T_FCST), length(COUNTRIES))
    for seed in seeds
        t0 = time()
        gl = fit_wave_global(U_all[:, TRAIN_IDX, :]; rng=MersenneTwister(seed), reg_nn=1e-4, reg_mult=1e-4,
                             reg_D=1e-5, adam_iters=120, lbfgs_iters=90, nn_scale=0.05)
        preds = gl.preds_fn(U_all[:, 51, :], 50.0, T_FCST)
        @assert all(isfinite, preds) "non-finite forecast for $sex seed $seed"
        sum_preds .+= preds
        open(io -> @printf(io, "%s,%d,%s,%.8e,%.8e,%d\n", sex, seed, seed == published, gl.loss, gl.loss0, gl.best_step),
             fits_path, "a")
        write_pop_rows(sex, string(seed), preds, U_all, M_all)
        @printf("%s seed %d: train loss %.6e (%.0f s)\n", sex, seed, gl.loss, time() - t0); flush(stdout)
    end
    write_pop_rows(sex, "ensemble", sum_preds ./ length(seeds), U_all, M_all)
end
println("MULTISTART_OK")
