#!/usr/bin/env julia
# Does age diffusion flatten genuine age structure over the forecast horizon?
#
# For every population, anchored model and horizon (h = 1, 8, 16) this measures
# three shape features of the forecast curve and of the observed curve in the same
# year: the young-adult accident hump's excess over the adult Gompertz line, the
# hump's peak age, and the adult (40-90) Gompertz slope. To avoid the upward bias
# of taking a maximum over noisy data, both curves get the same light
# Whittaker-Henderson smoothing (lambda = 10, zero weight on zero-death cells)
# before measuring, and the observed curve is a three-year average around the
# target year (2014-2016 for 2016). If diffusion over-smooths, the PDE forecasts'
# hump will shrink relative to the observed hump as the horizon grows.
#
# Output: results/shape_per_pop.csv
include(joinpath(@__DIR__, "..", "src", "MortalityWavePDE.jl"))
using .MortalityWavePDE
using Printf
using Random
using Statistics

const ROOT = normpath(joinpath(@__DIR__, ".."))
const T_FCST = collect(51.0:66.0)
const H = length(TEST_IDX)
const HORIZONS = (1, 8, 16)
const HUMP = 17:31     # ages 16-30 (1-based indices)
const GOMP = 41:61     # ages 40-60, for the line the hump is measured against
const SLOPE = 41:91    # ages 40-90

smooth(u, w) = (z = copy(u); z[3:end] .= whittaker_smooth(u[3:end], w[3:end], 10.0); z)

"Hump excess over the adult Gompertz line, hump peak age, and adult slope."
function shape(u)
    x = Float64.(AGES)
    X = hcat(ones(length(GOMP)), x[GOMP])
    a, b = X \ u[GOMP]
    excess = u[HUMP] .- (a .+ b .* x[HUMP])
    k = argmax(excess)
    Xs = hcat(ones(length(SLOPE)), x[SLOPE])
    slope = (Xs \ u[SLOPE])[2]
    return (excess=excess[k], peak_age=AGES[HUMP[k]], slope=slope)
end

"Observed reference: three-year average around year index j (clipped to the data), then smoothed."
function observed_shape(U, M, j)
    yrs = max(1, j - 1):min(size(U, 2), j + 1)
    length(yrs) < 3 && (yrs = (j - 2):j)
    u = [(v = [U[a, k] for k in yrs if M[a, k] > 0.0]; isempty(v) ? U[a, j] : mean(v)) for a in 1:N_X]
    w = [any(M[a, k] > 0.0 for k in yrs) ? 1.0 : 0.0 for a in 1:N_X]
    return shape(smooth(u, w))
end

Mf_raw, Mm_raw, Uf, Um = load_hmd_multi(joinpath(ROOT, "data", "hmd_21countries_0_99.csv"))
out = joinpath(ROOT, "results", "shape_per_pop.csv")
open(io -> println(io, "country,sex,model,horizon,year,hump_excess,peak_age,adult_slope,obs_hump_excess,obs_peak_age,obs_adult_slope"), out, "w")

for (sex, M_all, U_all, seed) in (("Female", Mf_raw, Uf, 42), ("Male", Mm_raw, Um, 142))
    t0 = time()
    gl = fit_wave_global(U_all[:, TRAIN_IDX, :]; rng=MersenneTwister(seed), reg_nn=1e-4, reg_mult=1e-4, reg_D=1e-5,
                         adam_iters=120, lbfgs_iters=90, nn_scale=0.05)
    gp = gl.preds_fn(U_all[:, 51, :], 50.0, T_FCST)
    ll = fit_li_lee(U_all[:, TRAIN_IDX, :], H)
    for c in eachindex(COUNTRIES)
        code = COUNTRIES[c]
        U, M = U_all[:, :, c], M_all[:, :, c]
        u_anc = U[:, 51]
        wc = fit_wave_const(U[:, TRAIN_IDX]; reg_D=1e-5)
        wu = fit_wave_ude(U[:, TRAIN_IDX]; rng=MersenneTwister(42 + c), reg_nn=1e-4, reg_D=1e-5,
                          adam_iters=120, lbfgs_iters=90, nn_scale=0.05)
        lc_f = fit_lee_carter(U[:, TRAIN_IDX], H)
        forecasts = [
            ("Wave-PDE-Global", gp[:, :, c]),
            ("Wave-PDE-UDE", wu.pred_fn(u_anc, 50.0, T_FCST)),
            ("Wave-PDE-Const", wc.pred_fn(u_anc, 50.0, T_FCST)),
            ("Li-Lee", ll.preds[:, :, c]),
            ("LC-Full", lc_f.pred),
            ("Naive-Last", repeat(u_anc, 1, H)),
        ]
        open(out, "a") do io
            for h in HORIZONS
                j = 51 + h
                o = observed_shape(U, M, j)
                for (model, P) in forecasts
                    s = shape(smooth(P[:, h], ones(N_X)))
                    @printf(io, "%s,%s,%s,%d,%d,%.6f,%d,%.6f,%.6f,%d,%.6f\n", code, sex, model, h, 2000 + h,
                            s.excess, s.peak_age, s.slope, o.excess, o.peak_age, o.slope)
                end
            end
        end
    end
    @printf("%s done in %.0f s\n", sex, time() - t0); flush(stdout)
end
println("SHAPE_CHECK_OK")
