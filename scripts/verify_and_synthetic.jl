#!/usr/bin/env julia
include(joinpath(@__DIR__, "..", "src", "MortalityWavePDE.jl"))
using .MortalityWavePDE
using ComponentArrays
using DifferentiationInterface
using FiniteDifferences
using ForwardDiff
using OrdinaryDiffEqTsit5
using Printf
using Random
using SciMLBase
using Statistics

const ROOT = normpath(joinpath(@__DIR__, ".."))
const RES_DIR = joinpath(ROOT, "results")
mkpath(RES_DIR)

println("=== 1. Exact Analytic Gompertz Wave Invariance (0-99 Grid, W_adult=1, W_diff=1) ===")
u_g0 = [-9.5 + 0.095 * x for x in AGES]
v_g = 0.22; D_g = 0.08
theta_g = ComponentArray(v0=[log(expm1(v_g))], D_raw=[log((D_g/0.5)/(1.0 - D_g/0.5))],
                         r0=[-25.0], Lr_raw=[0.0], r_inf=[0.0])
ones_m = ones(N_X)
t_chk = collect(1.0:16.0)
sol_g6 = solve_wave_pde_tsit5(u_g0, (0.0, 16.0), t_chk, D_g, MortalityWavePDE.vr_const, theta_g;
                              adult_mask=ones_m, diff_mask=ones_m, reltol=1e-6, abstol=1e-8)
sol_g8 = solve_wave_pde_tsit5(u_g0, (0.0, 16.0), t_chk, D_g, MortalityWavePDE.vr_const, theta_g;
                              adult_mask=ones_m, diff_mask=ones_m, reltol=1e-8, abstol=1e-10)
sol_g10 = solve_wave_pde_tsit5(u_g0, (0.0, 16.0), t_chk, D_g, MortalityWavePDE.vr_const, theta_g;
                               adult_mask=ones_m, diff_mask=ones_m, reltol=1e-10, abstol=1e-12)
exact_g = [-9.5 + 0.095 * (x - v_g * t) for x in AGES, t in t_chk]
err_g = maximum(abs.(sol_g10 .- exact_g))
err_6_10 = maximum(abs.(sol_g6 .- sol_g10))
err_8_10 = maximum(abs.(sol_g8 .- sol_g10))
@assert err_g < 1e-9 "Gompertz analytic check failed: $err_g"
@printf("Tsit5 vs exact Gompertz wave: %.2e | 1e-6 vs 1e-10: %.2e | 1e-8 vs 1e-10: %.2e  PASS\n",
        err_g, err_6_10, err_8_10)

println("\n=== 2. RK4 (dt=0.25) vs Adaptive Tsit5 (1e-10) on Full 0-99 ADR UDE ===")
rng = MersenneTwister(42)
# Realistic full-lifespan initial curve: infant cliff + young-adult hump + Gompertz wall
function make_lifespan_u0()
    return [log(0.015 * exp(-x / 1.5) + 0.0008 * exp(-0.5 * ((x - 22.0) / 6.0)^2) + 0.00004 * exp(0.095 * x))
            for x in AGES]
end
u0_life = make_lifespan_u0()
theta_ude_chk = ComponentArray(
    v0=[log(expm1(0.22))], D_raw=[log((0.08/0.5)/(1.0 - 0.08/0.5))],
    r0=[log(expm1(0.045))], Lr_raw=[log((10.0/28.0)/(1.0 - 10.0/28.0))],
    r_inf=[0.002],
    nn=ComponentArray(W1=0.12 .* randn(rng, 8), b1=0.05 .* randn(rng, 4), W2=0.12 .* randn(rng, 8)),
)
tsit_u = solve_wave_pde_tsit5(u0_life, (0.0, 16.0), t_chk, 0.08, MortalityWavePDE.vr_ude, theta_ude_chk;
                              reltol=1e-10, abstol=1e-12)
rk4_u = rk4_wave_rollout(u0_life, 0.0, 16, 0.08, MortalityWavePDE.vr_ude, theta_ude_chk; n_sub=4)
err_rk4 = maximum(abs.(rk4_u .- tsit_u))
@assert err_rk4 < 1e-4 "RK4 vs Tsit5 failed: $err_rk4"
@printf("RK4 (dt=0.25) vs Tsit5 (1e-10) on 0-99 ADR UDE: max_abs=%.2e  PASS\n", err_rk4)
# dt = 0.50 (n_sub = 2) is the step the multiple-shooting training losses use
rk4_u_050 = rk4_wave_rollout(u0_life, 0.0, 16, 0.08, MortalityWavePDE.vr_ude, theta_ude_chk; n_sub=2)
err_rk4_050 = maximum(abs.(rk4_u_050 .- tsit_u))
@assert err_rk4_050 < 1e-4 "RK4 (dt=0.50) vs Tsit5 failed: $err_rk4_050"
@printf("RK4 (dt=0.50) vs Tsit5 (1e-10) on 0-99 ADR UDE: max_abs=%.2e  PASS\n", err_rk4_050)

println("\n=== 3. AD Gradient Verification (ForwardDiff vs Central FiniteDifferences) ===")
U_mini = zeros(N_X, 12)
U_mini[:, 1] .= u0_life
U_mini[:, 2:12] .= rk4_wave_rollout(u0_life, 0.0, 11, 0.08, MortalityWavePDE.vr_ude, theta_ude_chk; n_sub=4)

loss_ude_ad = MortalityWavePDE.make_multishooting_loss(U_mini, MortalityWavePDE.vr_ude;
                                                       reg_nn=1e-4, reg_D=1e-5, t0_list=[1, 6], H=5, n_sub=4)
g_ad_u = DifferentiationInterface.gradient(loss_ude_ad, AutoForwardDiff(), theta_ude_chk)
g_fd_u = FiniteDifferences.grad(central_fdm(5, 1), loss_ude_ad, theta_ude_chk)[1]
abs_u = maximum(abs.(Vector(g_ad_u) .- Vector(g_fd_u)))
rel_u = maximum(abs.(Vector(g_ad_u) .- Vector(g_fd_u)) ./ max.(abs.(Vector(g_fd_u)), 1e-6))
@assert all(isfinite, g_ad_u) && rel_u < 1e-5 "UDE AD failed: $rel_u"
@printf("AD Wave-PDE-UDE (25 params): max_abs=%.2e  max_rel=%.2e  PASS\n", abs_u, rel_u)

U_mini3 = repeat(U_mini, 1, 1, 3)
cp_m = repeat([log(expm1(1.0)), log(expm1(1.0)), log((0.08/0.5)/(1.0 - 0.08/0.5)), 0.0], 3)
theta_gl_chk = ComponentArray(c_params=cp_m, nn=theta_ude_chk.nn)
loss_gl_ad = MortalityWavePDE.make_global_loss(U_mini3; reg_nn=1e-4, reg_mult=1e-4, reg_D=1e-5,
                                               t0_list=[1, 6], H=5, n_sub=4)
g_ad_g = DifferentiationInterface.gradient(loss_gl_ad, AutoForwardDiff(), theta_gl_chk)
g_fd_g = FiniteDifferences.grad(central_fdm(5, 1), loss_gl_ad, theta_gl_chk)[1]
abs_g = maximum(abs.(Vector(g_ad_g) .- Vector(g_fd_g)))
rel_g = maximum(abs.(Vector(g_ad_g) .- Vector(g_fd_g)) ./ max.(abs.(Vector(g_fd_g)), 1e-6))
@assert all(isfinite, g_ad_g) && rel_g < 1e-5 "Global AD failed: $rel_g"
@printf("AD Wave-PDE-Global (3-country, 32 params): max_abs=%.2e  max_rel=%.2e  PASS\n", abs_g, rel_g)

# The block-separable gradient grad_g! that training actually uses, against central finite differences
loss_gl_bs, grad_gl_bs! = MortalityWavePDE.make_global_loss_and_grad(U_mini3; reg_nn=1e-4, reg_mult=1e-4, reg_D=1e-5,
                                                                    t0_list=[1, 6], H=5)
g_bs = similar(Vector(theta_gl_chk))
grad_gl_bs!(g_bs, theta_gl_chk)
g_fd_bs = FiniteDifferences.grad(central_fdm(5, 1), loss_gl_bs, theta_gl_chk)[1]
abs_bs = maximum(abs.(g_bs .- Vector(g_fd_bs)))
rel_bs = maximum(abs.(g_bs .- Vector(g_fd_bs)) ./ max.(abs.(Vector(g_fd_bs)), 1e-6))
@assert all(isfinite, g_bs) && rel_bs < 1e-6 "Block-separable grad_g! failed: $rel_bs"
@printf("Block-separable grad_g! (3-country, 32 params): max_abs=%.2e  max_rel=%.2e  PASS\n", abs_bs, rel_bs)

# Merge (not overwrite): run_richman_baselines.jl owns the Richman AD rows in this file.
ver_rows = [
    @sprintf("Tsit5_vs_Gompertz_analytic,max_abs_diff,%.6e,1e-9,PASS", err_g),
    @sprintf("Tsit5_1e6_vs_1e10,max_abs_diff,%.6e,1e-5,PASS", err_6_10),
    @sprintf("Tsit5_1e8_vs_1e10,max_abs_diff,%.6e,1e-5,PASS", err_8_10),
    @sprintf("RK4_dt025_vs_Tsit5_ADR_UDE,max_abs_diff,%.6e,1e-4,PASS", err_rk4),
    @sprintf("RK4_dt050_vs_Tsit5_ADR_UDE,max_abs_diff,%.6e,1e-4,PASS", err_rk4_050),
    @sprintf("AD_Wave_PDE_UDE,max_abs_err,%.6e,1e-5,PASS", abs_u),
    @sprintf("AD_Wave_PDE_UDE,max_rel_err,%.6e,1e-5,PASS", rel_u),
    @sprintf("AD_Wave_PDE_Global,max_abs_err,%.6e,1e-5,PASS", abs_g),
    @sprintf("AD_Wave_PDE_Global,max_rel_err,%.6e,1e-5,PASS", rel_g),
    @sprintf("BlockSeparable_grad_g,max_abs_err,%.6e,1e-6,PASS", abs_bs),
    @sprintf("BlockSeparable_grad_g,max_rel_err,%.6e,1e-6,PASS", rel_bs),
]
ver_owned = Set(String(split(l, ",")[1]) for l in ver_rows)
merge_csv(joinpath(RES_DIR, "verification_summary.csv"), 1, ver_owned, ver_rows;
          header="check,metric,value,threshold,status", prepend=true)

println("\n=== 4. Synthetic Twin Recovery (Full 0-99 Lifespan, Gaussian Wave v*(x)) ===")
v_true = [0.12 + 0.24 * exp(-((x - 65.0) / 12.0)^2) for x in AGES]
r_true = [0.045 * exp(-x / 12.0) for x in AGES]
D_true = 0.08

function rhs_syn!(du, u, p, t)
    du[1] = -W_ADULT[1] * v_true[1] * (u[2] - u[1]) - r_true[1]
    @inbounds for j in 2:(N_X - 1)
        du[j] = -W_ADULT[j] * v_true[j] * (u[j] - u[j - 1]) +
                W_DIFF[j] * D_true * (u[j + 1] - 2.0 * u[j] + u[j - 1]) - r_true[j]
    end
    du[N_X] = -W_ADULT[N_X] * v_true[N_X] * (u[N_X] - u[N_X - 1]) - r_true[N_X]
end
prob_syn = ODEProblem(rhs_syn!, copy(u0_life), (0.0, 66.0))
sol_syn = solve(prob_syn, Tsit5(); saveat=collect(0.0:66.0), reltol=1e-10, abstol=1e-12)
@assert SciMLBase.successful_retcode(sol_syn)
U_clean = hcat([sol_syn.u[k] for k in 1:N_T]...)
rng_s = MersenneTwister(123)
U_noisy = U_clean .+ 0.015 .* randn(rng_s, N_X, N_T)

fit_c = fit_wave_const(U_noisy[:, TRAIN_IDX]; reg_D=1e-5)
fit_a = fit_wave_age_ude(U_noisy[:, TRAIN_IDX]; rng=MersenneTwister(42), reg_nn=1e-6, reg_D=1e-5,
                         adam_iters=250, lbfgs_iters=200, nn_scale=0.06)

t_fc = collect(51.0:66.0)
pred_c = fit_c.pred_fn(U_noisy[:, 51], 50.0, t_fc)
pred_a = fit_a.pred_fn(U_noisy[:, 51], 50.0, t_fc)
rmse_c = sqrt(mean(abs2, pred_c .- U_clean[:, TEST_IDX]))
rmse_a = sqrt(mean(abs2, pred_a .- U_clean[:, TEST_IDX]))

# Evaluate wave-speed recovery strictly on adult ages 40..99 where W_ADULT > 0.84
adult_idx = 41:100
adult_ages = AGES[adult_idx]
vt_a = v_true[adult_idx]
vu_a = fit_a.v_profile[adult_idx]
v_r2 = 1.0 - sum(abs2, vu_a .- vt_a) / sum(abs2, vt_a .- mean(vt_a))
v_rmse = sqrt(mean(abs2, vu_a .- vt_a))
v_corr = cor(vu_a, vt_a)

sres = fit_stlsq_wave(adult_ages, vu_a; threshold=0.02, ridge=1e-4)
s_r2 = 1.0 - sum(abs2, sres.yhat .- vt_a) / sum(abs2, vt_a .- mean(vt_a))
s_rmse = sqrt(mean(abs2, sres.yhat .- vt_a))

@printf("Holdout log-RMSE (0-99) vs clean: Const=%.4f | AgeUDE=%.4f\n", rmse_c, rmse_a)
@printf("Recovered D: Const=%.4f | AgeUDE=%.4f (true=%.4f)\n", fit_c.D, fit_a.D, D_true)
@printf("Adult (40-99) v(x): R2=%.3f | RMSE=%.4f | r=%.4f\n", v_r2, v_rmse, v_corr)
@printf("STLSQ xi=[1:%.4f, x:%.4f, x2:%.4f, g65:%.4f] -> SINDy R2=%.3f (RMSE=%.4f)\n",
        sres.xi[1], sres.xi[2], sres.xi[3], sres.xi[4], s_r2, s_rmse)

open(joinpath(RES_DIR, "synthetic_recovery.csv"), "w") do io
    println(io, "age,v_true,v_const,v_ude,v_sindy")
    for (idx_local, j) in enumerate(adult_idx)
        @printf(io, "%d,%.6f,%.6f,%.6f,%.6f\n", AGES[j], v_true[j], fit_c.v0, fit_a.v_profile[j], sres.yhat[idx_local])
    end
end

open(joinpath(RES_DIR, "synthetic_sindy.csv"), "w") do io
    println(io, "rmse_const,rmse_ude,D_true,D_const,D_ude,v_const,v_r2,v_rmse,v_corr,c_const,c_x,c_x2,c_gauss65,sindy_r2,sindy_rmse")
    @printf(io, "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
            rmse_c, rmse_a, D_true, fit_c.D, fit_a.D, fit_c.v0, v_r2, v_rmse, v_corr,
            sres.xi[1], sres.xi[2], sres.xi[3], sres.xi[4], s_r2, s_rmse)
end

println("\nSYNTHETIC_AND_VERIFY_OK")
