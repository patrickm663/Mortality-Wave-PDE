#!/usr/bin/env julia
# Check that committed per-population results still reproduce from the code.
#
# Refits the models that are quick to fit (LC-Full, LC-Recent, Li-Lee, their
# jump-off variants, Naive-Last, Wave-PDE-Const and Wave-PDE-Global; together 9
# of the 13 benchmark models) and compares every metric with
# results/per_pop_metrics.csv. The slow models (Wave-PDE-UDE, BlackBox-MLP and
# the Richman adaptations) are left to the full benchmark scripts.
#
# Tolerances: classical models are linear algebra and must match to printing
# precision. Wave-PDE-Const must match per population to a relative tolerance
# (REPRO_PDE_RTOL). Wave-PDE-Global is checked in aggregate only: its pooled male
# fit is sensitive to floating-point differences between machines (with identical
# package versions, an x86 runner lands on a slightly different optimum than the
# ARM phone that produced the results), so individual populations can move while
# the median log-RMSE stays put. Its median must match within REPRO_AGG_ATOL, and
# the per-population spread is reported. Exits non-zero if anything is outside.
include(joinpath(@__DIR__, "..", "src", "MortalityWavePDE.jl"))
using .MortalityWavePDE
using Printf
using Random
using Statistics

const ROOT = normpath(joinpath(@__DIR__, ".."))
const CLASSICAL_ATOL = 2e-6
const PDE_RTOL = parse(Float64, get(ENV, "REPRO_PDE_RTOL", "1e-3"))
const AGG_ATOL = parse(Float64, get(ENV, "REPRO_AGG_ATOL", "0.005"))
const AGGREGATE_ONLY = ("Wave-PDE-Global",)
const METRICS = (5 => "log_rmse", 6 => "rw_mse_1e4", 10 => "e0_mae", 12 => "a65_mae_pct", 14 => "adult_inversions")
const T_FCST = collect(51.0:66.0)
const H = length(TEST_IDX)

committed = Dict{Tuple{String,String,String},Vector{SubString{String}}}()
for l in readlines(joinpath(ROOT, "results", "per_pop_metrics.csv"))[2:end]
    f = split(l, ",")
    committed[(f[1], f[2], f[3])] = f
end

Mf_raw, Mm_raw, Uf, Um = load_hmd_multi(joinpath(ROOT, "data", "hmd_21countries_0_99.csv"))
worst = Dict{String,Float64}()  # model => worst deviation (abs for classical, rel for PDE)
failures = String[]
reproduced_rmse = Dict{Tuple{String,String,String},Float64}()

function check(code, sex, model, npe, Up, U_te, M_te; is_pde=false)
    aggregate_only = model in AGGREGATE_ONLY
    mine = split(metrics_line(code, sex, model, npe, evaluate_forecast(Up, U_te, M_te), 0.0, 1), ",")
    ref = committed[(code, sex, model)]
    reproduced_rmse[(code, sex, model)] = parse(Float64, mine[5])
    for (col, name) in METRICS
        a, b = parse(Float64, mine[col]), parse(Float64, ref[col])
        dev = is_pde ? abs(a - b) / max(abs(b), 1e-12) : abs(a - b)
        name == "adult_inversions" && (dev = abs(a - b) > (is_pde ? max(2.0, PDE_RTOL * b) : 0.0) ? Inf : 0.0)
        worst[model] = max(get(worst, model, 0.0), isfinite(dev) ? dev : 0.0)
        if !aggregate_only && dev > (is_pde ? PDE_RTOL : CLASSICAL_ATOL)
            push!(failures, "$model $code $sex $name: got $(mine[col]), committed $(ref[col])")
        end
    end
end

for (sex, M_all, U_all, seed) in (("Female", Mf_raw, Uf, 42), ("Male", Mm_raw, Um, 142))
    ll = fit_li_lee(U_all[:, TRAIN_IDX, :], H)
    gl = fit_wave_global(U_all[:, TRAIN_IDX, :]; rng=MersenneTwister(seed), reg_nn=1e-4, reg_mult=1e-4, reg_D=1e-5,
                         adam_iters=120, lbfgs_iters=90, nn_scale=0.05)
    gp = gl.preds_fn(U_all[:, 51, :], 50.0, T_FCST)
    for c in eachindex(COUNTRIES)
        code = COUNTRIES[c]
        U_te, M_te, u_anc = U_all[:, TEST_IDX, c], M_all[:, TEST_IDX, c], U_all[:, 51, c]
        lc_f = fit_lee_carter(U_all[:, TRAIN_IDX, c], H)
        lc_r = fit_lee_carter(U_all[:, 26:51, c], H)
        check(code, sex, "Naive-Last", 0.0, repeat(u_anc, 1, H), U_te, M_te)
        check(code, sex, "LC-Full", 202.0, lc_f.pred, U_te, M_te)
        check(code, sex, "LC-Recent", 202.0, lc_r.pred, U_te, M_te)
        check(code, sex, "Li-Lee", 211.6, ll.preds[:, :, c], U_te, M_te)
        check(code, sex, "LC-Full-JO", 202.0, jump_off(lc_f.pred, lc_f.fitted_last, u_anc), U_te, M_te)
        check(code, sex, "LC-Recent-JO", 202.0, jump_off(lc_r.pred, lc_r.fitted_last, u_anc), U_te, M_te)
        check(code, sex, "Li-Lee-JO", 211.6, jump_off(ll.preds[:, :, c], ll.fitted_last[:, c], u_anc), U_te, M_te)
        wc = fit_wave_const(U_all[:, TRAIN_IDX, c]; reg_D=1e-5)
        check(code, sex, "Wave-PDE-Const", 5.0, wc.pred_fn(u_anc, 50.0, T_FCST), U_te, M_te; is_pde=true)
        check(code, sex, "Wave-PDE-Global", 5.0, gp[:, :, c], U_te, M_te; is_pde=true)
    end
    println("$sex checked"); flush(stdout)
end

# Aggregate check and per-population spread for the aggregate-only models
agg_notes = String[]
for m in AGGREGATE_ONLY
    ks = [k for k in keys(reproduced_rmse) if k[3] == m]
    mine = median(reproduced_rmse[k] for k in ks)
    ref = median(parse(Float64, committed[k][5]) for k in ks)
    abs(mine - ref) > AGG_ATOL && push!(failures, @sprintf("%s median log-RMSE: got %.4f, committed %.4f", m, mine, ref))
    for sex in ("Female", "Male")
        d = [abs(reproduced_rmse[k] - parse(Float64, committed[k][5])) / parse(Float64, committed[k][5]) for k in ks if k[2] == sex]
        push!(agg_notes, @sprintf("%s %s: %d/%d populations move >1%% in log-RMSE (max %.1f%%)", m, sex,
                                  count(>(0.01), d), length(d), 100 * maximum(d)))
    end
    push!(agg_notes, @sprintf("%s median log-RMSE: reproduced %.4f, committed %.4f (tolerance %.3f)", m, mine, ref, AGG_ATOL))
end
foreach(println, agg_notes)

println("Worst deviation per model (absolute for classical models, relative for PDEs):")
for m in sort(collect(keys(worst)))
    @printf("  %-16s %.2e\n", m, worst[m])
end
# On GitHub Actions, also emit the report as annotations, which are readable without logging in
if get(ENV, "GITHUB_ACTIONS", "") == "true"
    println("::notice title=Reproducibility deviations::",
            join([@sprintf("%s %.2e", m, worst[m]) for m in sort(collect(keys(worst)))], "; "))
    import Pkg
    vers = Dict(d.name => d.version for d in values(Pkg.dependencies()))
    println("::notice title=Environment::Julia $(VERSION); ",
            join(["$k $(get(vers, k, "?"))" for k in ("Optim", "Optimisers", "Optimization", "OptimizationOptimJL",
                                                       "OptimizationOptimisers", "ForwardDiff", "OrdinaryDiffEqTsit5",
                                                       "SciMLBase", "LineSearches")], "; "))
    for note in agg_notes
        println("::notice title=Aggregate-only check::", note)
    end
    for f in first(failures, 10)
        println("::error title=Not reproduced::", f)
    end
end
if isempty(failures)
    @printf("REPRODUCIBILITY_OK: 8 models per population (classical atol %.0e, Wave-PDE-Const rtol %.0e) and Wave-PDE-Global in aggregate (atol %.3f)\n",
            CLASSICAL_ATOL, PDE_RTOL, AGG_ATOL)
else
    println("REPRODUCIBILITY_FAILED: $(length(failures)) value(s) outside tolerance; first ones:")
    foreach(println, first(failures, 10))
    exit(1)
end
