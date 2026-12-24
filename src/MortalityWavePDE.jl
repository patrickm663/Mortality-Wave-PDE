module MortalityWavePDE

using ComponentArrays
using DifferentiationInterface
using FiniteDifferences
using ForwardDiff
using LinearAlgebra
using Optimization
using OptimizationOptimisers
using OptimizationOptimJL
using OrdinaryDiffEqTsit5
using Printf
using Random
using SciMLBase
using Statistics

export COUNTRIES, AGES, YEARS, N_X, N_T, TRAIN_IDX, TEST_IDX, SHOOT_T0, SHOOT_H
export W_ADULT, W_DIFF, X_NORM, V_OFF_DEFAULT, sigmoid_mask
export load_hmd_multi, x_norm, t_sat, softplus, sigmoid
export mol_rhs!, solve_wave_pde_tsit5, rk4_wave_rollout
export fit_lee_carter, fit_li_lee, fit_blackbox_mlp
export fit_wave_const, fit_wave_age_ude, fit_wave_ude, fit_wave_global
export global_wave_field, compute_life_metrics_0_99, count_adult_inversions
export sindy_wave_basis, fit_stlsq_wave, compare_wave_candidates
export merge_csv, roughness, smoothness_line, age_curve_lines
export jump_off, evaluate_forecast, metrics_line, whittaker_smooth, make_anchor
export smooth_curve, age_shape, observed_age_shape
export SMOOTHNESS_HEADER, AGE_CURVE_HEADER

const COUNTRIES = [
    "AUS", "AUT", "BEL", "BGR", "CAN", "CHE", "CZE",
    "DNK", "ESP", "FIN", "FRATNP", "GBR_NP", "HUN", "IRL",
    "ITA", "JPN", "NLD", "NOR", "NZL_NP", "SWE", "USA",
]

const AGES = collect(0:99)
const YEARS = collect(1950:2016)
const N_X = length(AGES)     # 100
const N_T = length(YEARS)    # 67
const TRAIN_IDX = 1:51       # 1950..2000
const TEST_IDX = 52:67       # 2001..2016
const SHOOT_T0 = [1, 11, 21, 31, 41]  # 1950, 1960, 1970, 1980, 1990 (H=10 => covers to 2000)
const SHOOT_H = 10

@inline x_norm(x) = (x - 50.0) / 50.0
@inline x_norm_adult(x) = (x - 65.0) / 25.0
@inline t_sat(t) = tanh((t - 30.0) / 18.0)
@inline softplus(x) = x > 20.0 ? x : log1p(exp(x))
@inline inv_softplus(y::Float64) = y > 20.0 ? y : log(expm1(max(y, 1e-6)))
@inline sigmoid(x) = x >= 0.0 ? 1.0 / (1.0 + exp(-x)) : exp(x) / (1.0 + exp(x))
@inline inv_sigmoid(p::Float64) = log(clamp(p, 1e-6, 1.0 - 1e-6) / (1.0 - clamp(p, 1e-6, 1.0 - 1e-6)))

const X_NORM = [x_norm(Float64(x)) for x in AGES]
const W_ADULT = [sigmoid((Float64(x) - 30.0) / 6.0) for x in AGES]
const W_DIFF  = [sigmoid((Float64(x) - 5.0) / 2.0) for x in AGES]
const V_OFF_DEFAULT = -1.40  # global wave-speed prior: v_base = softplus(V_OFF + dv) ~ 0.22 yr/yr

"""Logistic age mask `sigmoid((x - centre) / width)` on ages 0-99 (as used for W_ADULT and W_DIFF)."""
sigmoid_mask(centre::Real, width::Real) = [sigmoid((Float64(x) - centre) / width) for x in AGES]

function load_hmd_multi(path::AbstractString)
    lines = readlines(path)
    header = split(strip(lines[1]), ",")
    col = Dict(h => i for (i, h) in enumerate(header))
    c_idx = Dict(c => i for (i, c) in enumerate(COUNTRIES))
    n_c = length(COUNTRIES)
    # Arrays indexed [age 1..100, year 1..67, country 1..21]
    Mf_raw = zeros(N_X, N_T, n_c)
    Mm_raw = zeros(N_X, N_T, n_c)
    Uf = zeros(N_X, N_T, n_c)
    Um = zeros(N_X, N_T, n_c)
    for line in @view lines[2:end]
        isempty(strip(line)) && continue
        row = split(strip(line), ",")
        ci = c_idx[row[col["country"]]]
        j = parse(Int, row[col["age"]]) + 1
        k = parse(Int, row[col["year"]]) - 1949
        mr = parse(Float64, row[col["mx_raw"]])
        ul = parse(Float64, row[col["u_log"]])
        if row[col["sex"]] == "Female"
            Mf_raw[j, k, ci] = mr
            Uf[j, k, ci] = ul
        else
            Mm_raw[j, k, ci] = mr
            Um[j, k, ci] = ul
        end
    end
    return Mf_raw, Mm_raw, Uf, Um
end

# 1 -> 4 -> 1 tanh MLP (12 params: W1[4], b1[4], W2[4]; no output bias)
@inline function mlp1(x, nn)
    h1 = tanh(nn.W1[1] * x + nn.b1[1])
    h2 = tanh(nn.W1[2] * x + nn.b1[2])
    h3 = tanh(nn.W1[3] * x + nn.b1[3])
    h4 = tanh(nn.W1[4] * x + nn.b1[4])
    return nn.W2[1] * h1 + nn.W2[2] * h2 + nn.W2[3] * h3 + nn.W2[4] * h4
end

# 2 -> 4 -> 2 tanh MLP (20 params: W1[8], b1[4], W2[8]; no output bias)
@inline function mlp2_2(x1, x2, nn)
    W1 = nn.W1; b1 = nn.b1; W2 = nn.W2
    h1 = tanh(W1[1] * x1 + W1[2] * x2 + b1[1])
    h2 = tanh(W1[3] * x1 + W1[4] * x2 + b1[2])
    h3 = tanh(W1[5] * x1 + W1[6] * x2 + b1[3])
    h4 = tanh(W1[7] * x1 + W1[8] * x2 + b1[4])
    o1 = W2[1] * h1 + W2[2] * h2 + W2[3] * h3 + W2[4] * h4
    o2 = W2[5] * h1 + W2[6] * h2 + W2[7] * h3 + W2[8] * h4
    return (o1, o2)
end

# 2 -> 8 -> 1 tanh MLP for BlackBox-MLP (33 params)
@inline function mlp_bb(x1, x2, p)
    s = p.b2[1]
    @inbounds for i in 1:8
        s += p.W2[i] * tanh(p.W1[2i - 1] * x1 + p.W1[2i] * x2 + p.b1[i])
    end
    return s
end

# Model-specific (v_j, r_j, D) evaluators
@inline function vr_const(theta, j::Int, t)
    v = min(softplus(theta.v0[1]), 1.0)
    r0 = softplus(theta.r0[1])
    Lr = 2.0 + 28.0 * sigmoid(theta.Lr_raw[1])
    r = r0 * exp(-Float64(AGES[j]) / Lr) + theta.r_inf[1]
    return (v, r)
end

@inline function vr_age_ude(theta, j::Int, t)
    v = min(softplus(theta.v0[1] + mlp1(x_norm_adult(Float64(AGES[j])), theta.nn)), 1.0)
    r0 = softplus(theta.r0[1])
    Lr = 2.0 + 28.0 * sigmoid(theta.Lr_raw[1])
    r = r0 * exp(-Float64(AGES[j]) / Lr) + theta.r_inf[1]
    return (v, r)
end

@inline function vr_ude(theta, j::Int, t)
    dv, dr = mlp2_2(X_NORM[j], t_sat(t), theta.nn)
    v = min(softplus(theta.v0[1] + dv), 1.0)
    r0 = softplus(theta.r0[1])
    Lr = 2.0 + 28.0 * sigmoid(theta.Lr_raw[1])
    r = r0 * exp(-Float64(AGES[j]) / Lr) + theta.r_inf[1] + 0.04 * dr
    return (v, r)
end

@inline function global_vr_base(nn, j::Int, t; v_off::Float64=V_OFF_DEFAULT)
    dv, dr = mlp2_2(X_NORM[j], t_sat(t), nn)
    # Neutral base: v ~ 0.22 yr/yr, infant sink ~ 0.045 * exp(-x/12)
    v_glob = min(softplus(v_off + dv), 1.0)
    r_glob = 0.045 * exp(-Float64(AGES[j]) / 12.0) + 0.03 * dr
    return (v_glob, r_glob)
end

function global_wave_field(nn, age_j::Int, t_val::Float64)
    return global_vr_base(nn, age_j, t_val)
end

@inline function diff_coeff(D_raw)
    return 0.5 * sigmoid(D_raw)
end

# General ADR PDE RHS (Method of Lines on ages 0..99)
function mol_rhs!(du, u, t, D, vr_fn, p; adult_mask=W_ADULT, diff_mask=W_DIFF)
    @inbounds begin
        # j = 1 (age 0)
        v1, r1 = vr_fn(p, 1, t)
        du[1] = -adult_mask[1] * v1 * (u[2] - u[1]) - r1
        # interior j = 2..99 (ages 1..98)
        for j in 2:(N_X - 1)
            vj, rj = vr_fn(p, j, t)
            du[j] = -adult_mask[j] * vj * (u[j] - u[j - 1]) +
                    diff_mask[j] * D * (u[j + 1] - 2.0 * u[j] + u[j - 1]) - rj
        end
        # j = 100 (age 99): zero-curvature Gompertz Neumann boundary
        vN, rN = vr_fn(p, N_X, t)
        du[N_X] = -adult_mask[N_X] * vN * (u[N_X] - u[N_X - 1]) - rN
    end
    return nothing
end

function solve_wave_pde_tsit5(u0::Vector{Float64}, tspan::Tuple{Float64, Float64},
                              saveat, D::Float64, vr_fn, p;
                              adult_mask=W_ADULT, diff_mask=W_DIFF,
                              reltol=1e-8, abstol=1e-10)
    function rhs!(du, u, prm, t)
        mol_rhs!(du, u, t, D, vr_fn, prm; adult_mask=adult_mask, diff_mask=diff_mask)
    end
    prob = ODEProblem(rhs!, copy(u0), tspan, p)
    sol = solve(prob, Tsit5(); saveat=saveat, reltol=reltol, abstol=abstol, maxiters=50_000)
    @assert SciMLBase.successful_retcode(sol) "Tsit5 solve failed: $(sol.retcode)"
    out = Matrix{Float64}(undef, N_X, length(saveat))
    @inbounds for k in eachindex(saveat)
        out[:, k] .= sol.u[k]
    end
    return out
end

function rk4_wave_rollout(u0::AbstractVector, t0::Float64, H::Int, D, vr_fn, p;
                          adult_mask=W_ADULT, diff_mask=W_DIFF, n_sub::Int=4)
    T = typeof(float(D) + float(u0[1]))
    dt = 1.0 / n_sub
    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0
    u = T.(u0)
    tmp = Vector{T}(undef, N_X)
    k1 = Vector{T}(undef, N_X)
    k2 = Vector{T}(undef, N_X)
    k3 = Vector{T}(undef, N_X)
    k4 = Vector{T}(undef, N_X)
    out = Matrix{T}(undef, N_X, H)
    t = t0
    @inbounds for h in 1:H
        for _ in 1:n_sub
            mol_rhs!(k1, u, t, D, vr_fn, p; adult_mask=adult_mask, diff_mask=diff_mask)
            for j in 1:N_X; tmp[j] = u[j] + half_dt * k1[j]; end
            mol_rhs!(k2, tmp, t + half_dt, D, vr_fn, p; adult_mask=adult_mask, diff_mask=diff_mask)
            for j in 1:N_X; tmp[j] = u[j] + half_dt * k2[j]; end
            mol_rhs!(k3, tmp, t + half_dt, D, vr_fn, p; adult_mask=adult_mask, diff_mask=diff_mask)
            for j in 1:N_X; tmp[j] = u[j] + dt * k3[j]; end
            mol_rhs!(k4, tmp, t + dt, D, vr_fn, p; adult_mask=adult_mask, diff_mask=diff_mask)
            for j in 1:N_X
                u[j] += sixth_dt * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j])
            end
            t += dt
        end
        for j in 1:N_X; out[j, h] = u[j]; end
    end
    return out
end

function make_multishooting_loss(U_train::Matrix{Float64}, vr_fn;
                                 reg_nn::Float64=1e-4, reg_D::Float64=1e-5,
                                 t0_list=SHOOT_T0, H::Int=SHOOT_H, n_sub::Int=2,
                                 adult_mask=W_ADULT, diff_mask=W_DIFF)
    n_win = length(t0_list)
    inv_cnt = 1.0 / (n_win * H * N_X)
    function loss(theta)
        T = eltype(theta)
        D = diff_coeff(theta.D_raw[1])
        dt = 1.0 / n_sub
        half_dt = 0.5 * dt
        sixth_dt = dt / 6.0
        u = Vector{T}(undef, N_X)
        tmp = Vector{T}(undef, N_X)
        k1 = Vector{T}(undef, N_X)
        k2 = Vector{T}(undef, N_X)
        k3 = Vector{T}(undef, N_X)
        k4 = Vector{T}(undef, N_X)
        sse = zero(T)
        @inbounds for w_idx in 1:n_win
            k0 = t0_list[w_idx]
            for j in 1:N_X; u[j] = U_train[j, k0]; end
            t = Float64(k0 - 1)
            for h in 1:H
                for _ in 1:n_sub
                    mol_rhs!(k1, u, t, D, vr_fn, theta; adult_mask=adult_mask, diff_mask=diff_mask)
                    for j in 1:N_X; tmp[j] = u[j] + half_dt * k1[j]; end
                    mol_rhs!(k2, tmp, t + half_dt, D, vr_fn, theta; adult_mask=adult_mask, diff_mask=diff_mask)
                    for j in 1:N_X; tmp[j] = u[j] + half_dt * k2[j]; end
                    mol_rhs!(k3, tmp, t + half_dt, D, vr_fn, theta; adult_mask=adult_mask, diff_mask=diff_mask)
                    for j in 1:N_X; tmp[j] = u[j] + dt * k3[j]; end
                    mol_rhs!(k4, tmp, t + dt, D, vr_fn, theta; adult_mask=adult_mask, diff_mask=diff_mask)
                    for j in 1:N_X
                        u[j] += sixth_dt * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j])
                    end
                    t += dt
                end
                col = k0 + h
                for j in 1:N_X
                    d = u[j] - U_train[j, col]
                    sse += d * d
                end
            end
        end
        pen = zero(T)
        if hasproperty(theta, :nn) && reg_nn > 0.0
            pen += reg_nn * (sum(abs2, theta.nn.W1) + sum(abs2, theta.nn.b1) + sum(abs2, theta.nn.W2))
        end
        if reg_D > 0.0
            pen += reg_D * D * D
        end
        return sse * inv_cnt + pen
    end
    return loss
end

# Precomputed-table global (v_glob, r_glob) on quarter-year nodes t = 0.25*(m-1)
# For n_sub = 2 (dt = 0.50, half_dt = 0.25), every RK4 stage lands strictly on an integer node!
function fill_global_tables!(V_tbl, R_tbl, nn, n_nodes::Int; v_off::Float64=V_OFF_DEFAULT)
    @inbounds for m in 1:n_nodes
        t = 0.25 * Float64(m - 1)
        ts = t_sat(t)
        for j in 1:N_X
            dv, dr = mlp2_2(X_NORM[j], ts, nn)
            V_tbl[j, m] = min(softplus(v_off + dv), 1.0)
            R_tbl[j, m] = 0.045 * exp(-Float64(AGES[j]) / 12.0) + 0.03 * dr
        end
    end
    return nothing
end

@inline function mol_rhs_tbl!(du, u, V_tbl, R_tbl, tidx::Int, alpha_c, beta_c, D_c, r_inf_c,
                              wa::Vector{Float64}=W_ADULT, wd::Vector{Float64}=W_DIFF)
    @inbounds begin
        v1 = min(alpha_c * V_tbl[1, tidx], 1.0)
        r1 = beta_c * R_tbl[1, tidx] + r_inf_c
        du[1] = -wa[1] * v1 * (u[2] - u[1]) - r1
        for j in 2:(N_X - 1)
            vj = min(alpha_c * V_tbl[j, tidx], 1.0)
            rj = beta_c * R_tbl[j, tidx] + r_inf_c
            du[j] = -wa[j] * vj * (u[j] - u[j - 1]) +
                    wd[j] * D_c * (u[j + 1] - 2.0 * u[j] + u[j - 1]) - rj
        end
        vN = min(alpha_c * V_tbl[N_X, tidx], 1.0)
        rN = beta_c * R_tbl[N_X, tidx] + r_inf_c
        du[N_X] = -wa[N_X] * vN * (u[N_X] - u[N_X - 1]) - rN
    end
    return nothing
end

function country_shooting_sse(U_all_tr::Array{Float64, 3}, c::Int,
                              alpha_c, beta_c, D_c, r_inf_c,
                              V_tbl, R_tbl, t0_list, H::Int;
                              adult_mask::Vector{Float64}=W_ADULT, diff_mask::Vector{Float64}=W_DIFF)
    T = typeof(float(alpha_c) + float(beta_c) + float(D_c) + float(r_inf_c) + float(V_tbl[1, 1]))
    dt = 0.50
    half_dt = 0.25
    sixth_dt = dt / 6.0
    u = Vector{T}(undef, N_X)
    tmp = Vector{T}(undef, N_X)
    k1 = Vector{T}(undef, N_X)
    k2 = Vector{T}(undef, N_X)
    k3 = Vector{T}(undef, N_X)
    k4 = Vector{T}(undef, N_X)
    sse = zero(T)
    @inbounds for w_idx in eachindex(t0_list)
        k0 = t0_list[w_idx]
        for j in 1:N_X; u[j] = U_all_tr[j, k0, c]; end
        # t = k0 - 1 => quarter-year index = 4*(k0 - 1) + 1
        tidx = 4 * (k0 - 1) + 1
        for h in 1:H
            for _ in 1:2 # n_sub = 2 => dt = 0.50
                mol_rhs_tbl!(k1, u, V_tbl, R_tbl, tidx, alpha_c, beta_c, D_c, r_inf_c, adult_mask, diff_mask)
                for j in 1:N_X; tmp[j] = u[j] + half_dt * k1[j]; end
                mol_rhs_tbl!(k2, tmp, V_tbl, R_tbl, tidx + 1, alpha_c, beta_c, D_c, r_inf_c, adult_mask, diff_mask)
                for j in 1:N_X; tmp[j] = u[j] + half_dt * k2[j]; end
                mol_rhs_tbl!(k3, tmp, V_tbl, R_tbl, tidx + 1, alpha_c, beta_c, D_c, r_inf_c, adult_mask, diff_mask)
                for j in 1:N_X; tmp[j] = u[j] + dt * k3[j]; end
                mol_rhs_tbl!(k4, tmp, V_tbl, R_tbl, tidx + 2, alpha_c, beta_c, D_c, r_inf_c, adult_mask, diff_mask)
                for j in 1:N_X
                    u[j] += sixth_dt * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j])
                end
                tidx += 2
            end
            col = k0 + h
            for j in 1:N_X
                d = u[j] - U_all_tr[j, col, c]
                sse += d * d
            end
        end
    end
    return sse
end

# Pooled multi-country global PDE UDE loss + exact block-separable ForwardDiff gradient
function make_global_loss_and_grad(U_all_tr::Array{Float64, 3};
                                   reg_nn::Float64=1e-4, reg_mult::Float64=1e-4, reg_D::Float64=1e-5,
                                   t0_list=SHOOT_T0, H::Int=SHOOT_H,
                                   adult_mask::Vector{Float64}=W_ADULT, diff_mask::Vector{Float64}=W_DIFF,
                                   v_off::Float64=V_OFF_DEFAULT)
    n_c = size(U_all_tr, 3)
    n_win = length(t0_list)
    inv_cnt = 1.0 / (n_c * n_win * H * N_X)
    max_t = maximum(t0_list) - 1 + H
    n_nodes = 4 * max_t + 1 # exact quarter-year nodes needed
    nn_ax = ComponentArrays.getaxes(ComponentArray(W1=zeros(8), b1=zeros(4), W2=zeros(8)))

    function loss_nn_fixed_c(cp_f64::Vector{Float64}, nn_vec)
        T = eltype(nn_vec)
        nn = ComponentArray(nn_vec, nn_ax)
        V_tbl = Matrix{T}(undef, N_X, n_nodes)
        R_tbl = Matrix{T}(undef, N_X, n_nodes)
        fill_global_tables!(V_tbl, R_tbl, nn, n_nodes; v_off=v_off)
        sse = zero(T)
        @inbounds for c in 1:n_c
            off = 4 * (c - 1)
            alpha_c = softplus(cp_f64[off + 1])
            beta_c  = softplus(cp_f64[off + 2])
            D_c     = diff_coeff(cp_f64[off + 3])
            r_inf_c = cp_f64[off + 4]
            sse += country_shooting_sse(U_all_tr, c, alpha_c, beta_c, D_c, r_inf_c,
                                        V_tbl, R_tbl, t0_list, H;
                                        adult_mask=adult_mask, diff_mask=diff_mask)
        end
        nn_pen = reg_nn * sum(abs2, nn_vec)
        return sse * inv_cnt + nn_pen
    end

    function loss_full(theta)
        T = eltype(theta)
        nn = theta.nn
        V_tbl = Matrix{T}(undef, N_X, n_nodes)
        R_tbl = Matrix{T}(undef, N_X, n_nodes)
        fill_global_tables!(V_tbl, R_tbl, nn, n_nodes; v_off=v_off)
        sse = zero(T)
        mult_pen = zero(T)
        D_pen = zero(T)
        @inbounds for c in 1:n_c
            off = 4 * (c - 1)
            alpha_c = softplus(theta.c_params[off + 1])
            beta_c  = softplus(theta.c_params[off + 2])
            D_c     = diff_coeff(theta.c_params[off + 3])
            r_inf_c = theta.c_params[off + 4]
            mult_pen += (alpha_c - 1.0)^2 + (beta_c - 1.0)^2
            D_pen += D_c * D_c
            sse += country_shooting_sse(U_all_tr, c, alpha_c, beta_c, D_c, r_inf_c,
                                        V_tbl, R_tbl, t0_list, H;
                                        adult_mask=adult_mask, diff_mask=diff_mask)
        end
        nn_pen = reg_nn * (sum(abs2, nn.W1) + sum(abs2, nn.b1) + sum(abs2, nn.W2))
        return sse * inv_cnt + nn_pen + reg_mult * (mult_pen / n_c) + reg_D * (D_pen / n_c)
    end

    function grad_full!(G, theta)
        cp_len = 4 * n_c
        cp_f64 = Float64.(Vector(theta.c_params))
        nn_f64 = Float64.(Vector(theta.nn))
        # 1. Exact gradient w.r.t. 20 shared NN params (2 ForwardDiff chunks, shared table)
        g_nn = ForwardDiff.gradient(nv -> loss_nn_fixed_c(cp_f64, nv), nn_f64)
        G[(cp_len + 1):(cp_len + 20)] .= g_nn
        # 2. Precompute Float64 (V_tbl, R_tbl) ONCE, then exact 4-param gradient per country
        nn_ca = ComponentArray(nn_f64, nn_ax)
        V_f64 = Matrix{Float64}(undef, N_X, n_nodes)
        R_f64 = Matrix{Float64}(undef, N_X, n_nodes)
        fill_global_tables!(V_f64, R_f64, nn_ca, n_nodes; v_off=v_off)
        @inbounds for c in 1:n_c
            off = 4 * (c - 1)
            cp_c = cp_f64[(off + 1):(off + 4)]
            g_c = ForwardDiff.gradient(cp_c) do p4
                alpha_c = softplus(p4[1])
                beta_c  = softplus(p4[2])
                D_c     = diff_coeff(p4[3])
                r_inf_c = p4[4]
                sse_c = country_shooting_sse(U_all_tr, c, alpha_c, beta_c, D_c, r_inf_c,
                                             V_f64, R_f64, t0_list, H;
                                             adult_mask=adult_mask, diff_mask=diff_mask)
                mpen_c = (alpha_c - 1.0)^2 + (beta_c - 1.0)^2
                return sse_c * inv_cnt + (reg_mult / n_c) * mpen_c + (reg_D / n_c) * D_c * D_c
            end
            G[(off + 1):(off + 4)] .= g_c
        end
        return nothing
    end

    return loss_full, grad_full!
end

function make_global_loss(U_all_tr::Array{Float64, 3};
                          reg_nn::Float64=1e-4, reg_mult::Float64=1e-4, reg_D::Float64=1e-5,
                          t0_list=SHOOT_T0, H::Int=SHOOT_H, n_sub::Int=2)
    loss_full, _ = make_global_loss_and_grad(U_all_tr; reg_nn=reg_nn, reg_mult=reg_mult,
                                             reg_D=reg_D, t0_list=t0_list, H=H)
    return loss_full
end

function two_stage_optimise(loss_fn, theta0; adam_lr=0.03, adam_iters=140, lbfgs_iters=100)
    l0 = Float64(loss_fn(theta0))
    best_loss = l0
    best_step = 0
    counter = Ref(0)
    optf = OptimizationFunction((u, p) -> loss_fn(u), Optimization.AutoForwardDiff())
    function cb(state, l)
        counter[] += 1
        if isfinite(l) && l < best_loss
            best_loss = Float64(l)
            best_step = counter[]
        end
        return false
    end
    prob1 = OptimizationProblem(optf, copy(theta0))
    res1 = solve(prob1, OptimizationOptimisers.Adam(adam_lr); maxiters=adam_iters, callback=cb)
    u1 = all(isfinite, res1.u) ? res1.u : theta0
    l1 = Float64(loss_fn(u1))
    prob2 = OptimizationProblem(optf, copy(u1))
    res2 = solve(prob2, OptimizationOptimJL.LBFGS(); maxiters=lbfgs_iters, callback=cb)
    final_u = u1
    final_l = l1
    if all(isfinite, res2.u)
        l2 = Float64(loss_fn(res2.u))
        if isfinite(l2) && l2 <= final_l
            final_u = res2.u
            final_l = l2
        end
    end
    if final_l < l0 && best_step == 0
        best_step = 1
    end
    return final_u, final_l, best_step, l0
end

# 1. Lee-Carter (1992) SVD + Random Walk with Drift
function fit_lee_carter(U_sub::Matrix{Float64}, h_fcst::Int)
    ax = vec(mean(U_sub; dims=2))
    Z = U_sub .- ax
    F = svd(Z)
    bx = F.U[:, 1]
    kt = F.S[1] .* F.V[:, 1]
    s_b = sum(bx)
    bx = bx ./ s_b
    kt = kt .* s_b
    drift = (kt[end] - kt[1]) / (length(kt) - 1)
    pred = Matrix{Float64}(undef, N_X, h_fcst)
    for h in 1:h_fcst
        pred[:, h] .= ax .+ bx .* (kt[end] + h * drift)
    end
    fitted_last = ax .+ bx .* kt[end]  # fitted curve in the jump-off (last training) year
    return (ax=ax, bx=bx, kt=kt, drift=drift, pred=pred, fitted_last=fitted_last)
end

# 2. Li-Lee (2005) coherent multi-population Lee-Carter per sex
function fit_li_lee(U_all_tr::Array{Float64, 3}, h_fcst::Int)
    n_t = size(U_all_tr, 2)
    n_c = size(U_all_tr, 3)
    U_bar = dropdims(mean(U_all_tr; dims=3); dims=3)
    lc_glob = fit_lee_carter(U_bar, h_fcst)
    preds = Array{Float64, 3}(undef, N_X, h_fcst, n_c)
    fitted_last = Matrix{Float64}(undef, N_X, n_c)
    for c in 1:n_c
        ax_c = vec(mean(U_all_tr[:, :, c]; dims=2))
        resid = (U_all_tr[:, :, c] .- ax_c) .- (lc_glob.bx * lc_glob.kt')
        Fc = svd(resid)
        bx_c = Fc.U[:, 1]
        kt_c = Fc.S[1] .* Fc.V[:, 1]
        # Stationary AR(1) for country deviation k_{t,c}: k_t = c0 + phi * k_{t-1}
        x_lag = kt_c[1:(n_t - 1)]
        y_cur = kt_c[2:n_t]
        X = hcat(ones(n_t - 1), x_lag)
        coef = X \ y_cur
        c0 = coef[1]
        phi = clamp(coef[2], -0.95, 0.95)
        k_cur = kt_c[end]
        fitted_last[:, c] .= ax_c .+ lc_glob.bx .* lc_glob.kt[end] .+ bx_c .* kt_c[end]
        for h in 1:h_fcst
            k_cur = c0 + phi * k_cur
            preds[:, h, c] .= ax_c .+ lc_glob.bx .* (lc_glob.kt[end] + h * lc_glob.drift) .+ bx_c .* k_cur
        end
    end
    return (glob=lc_glob, preds=preds, fitted_last=fitted_last)
end

"""
    jump_off(pred, fitted_last, u_anchor)

Lee-Miller (2001) jump-off adjustment: shift a factor-model forecast `pred`
(ages x horizons) so that it starts from the observed jump-off curve `u_anchor`
instead of the model's own fitted curve `fitted_last` in that year. Only the
model's projected change since the jump-off year is kept.
"""
jump_off(pred::AbstractMatrix, fitted_last::AbstractVector, u_anchor::AbstractVector) =
    pred .+ (u_anchor .- fitted_last)

# 3. BlackBox-MLP (2 -> 8 -> 1, 33 params/pop)
function fit_blackbox_mlp(U_train::Matrix{Float64}; rng=MersenneTwister(42), reg_nn=1e-4)
    n_tr = size(U_train, 2)
    t_sats = [t_sat(Float64(k - 1)) for k in 1:n_tr]
    theta0 = ComponentArray(
        W1 = 0.25 .* randn(rng, 16),
        b1 = zeros(8),
        W2 = 0.25 .* randn(rng, 8),
        b2 = [mean(U_train)],
    )
    inv_cnt = 1.0 / (N_X * n_tr)
    function loss(p)
        sse = zero(eltype(p))
        @inbounds for k in 1:n_tr
            ts = t_sats[k]
            for j in 1:N_X
                d = mlp_bb(X_NORM[j], ts, p) - U_train[j, k]
                sse += d * d
            end
        end
        return sse * inv_cnt + reg_nn * (sum(abs2, p.W1) + sum(abs2, p.b1) + sum(abs2, p.W2))
    end
    u, l, bstep, l0 = two_stage_optimise(loss, theta0; adam_lr=0.05, adam_iters=220, lbfgs_iters=180)
    pred_fn = yrs_t -> begin
        out = Matrix{Float64}(undef, N_X, length(yrs_t))
        for (idx, t_val) in enumerate(yrs_t)
            ts = t_sat(Float64(t_val))
            for j in 1:N_X
                out[j, idx] = mlp_bb(X_NORM[j], ts, u)
            end
        end
        return out
    end
    return (params=u, pred_fn=pred_fn, loss=l, loss0=l0, best_step=bstep)
end

# 4. Wave-PDE-Const (5 params/pop: v0, D, r0, Lr, r_inf)
function fit_wave_const(U_train::Matrix{Float64}; reg_D=1e-5, t0_list=SHOOT_T0, H=SHOOT_H,
                        adult_mask::Vector{Float64}=W_ADULT, diff_mask::Vector{Float64}=W_DIFF)
    theta0 = ComponentArray(
        v0=[inv_softplus(0.20)],
        D_raw=[inv_sigmoid(0.08 / 0.5)],
        r0=[inv_softplus(0.045)],
        Lr_raw=[inv_sigmoid((12.0 - 2.0) / 28.0)],
        r_inf=[0.0],
    )
    loss = make_multishooting_loss(U_train, vr_const; reg_nn=0.0, reg_D=reg_D, t0_list=t0_list, H=H,
                                   adult_mask=adult_mask, diff_mask=diff_mask)
    u, l, bstep, l0 = two_stage_optimise(loss, theta0; adam_lr=0.05, adam_iters=120, lbfgs_iters=100)
    D = diff_coeff(u.D_raw[1])
    pred_fn = (u0, t0, t_end_vec) -> solve_wave_pde_tsit5(u0, (t0, Float64(t_end_vec[end])), t_end_vec, D, vr_const, u;
                                                           adult_mask=adult_mask, diff_mask=diff_mask)
    return (params=u, v0=min(softplus(u.v0[1]), 1.0), D=D,
            r0=softplus(u.r0[1]), Lr=2.0 + 28.0 * sigmoid(u.Lr_raw[1]), r_inf=u.r_inf[1],
            pred_fn=pred_fn, loss=l, loss0=l0, best_step=bstep)
end

# 5. Wave-PDE-AgeUDE (17 params: used in Synthetic Twin)
function fit_wave_age_ude(U_train::Matrix{Float64}; rng=MersenneTwister(42), reg_nn=1e-6, reg_D=1e-5,
                          t0_list=SHOOT_T0, H=SHOOT_H, adam_iters=250, lbfgs_iters=200, nn_scale=0.06)
    base = fit_wave_const(U_train; reg_D=reg_D, t0_list=t0_list, H=H)
    nn0 = ComponentArray(W1 = nn_scale .* randn(rng, 4), b1 = zeros(4), W2 = nn_scale .* randn(rng, 4))
    theta0 = ComponentArray(
        v0=copy(base.params.v0), D_raw=copy(base.params.D_raw),
        r0=copy(base.params.r0), Lr_raw=copy(base.params.Lr_raw),
        r_inf=copy(base.params.r_inf), nn=nn0,
    )
    loss = make_multishooting_loss(U_train, vr_age_ude; reg_nn=reg_nn, reg_D=reg_D, t0_list=t0_list, H=H)
    u, l, bstep, l0 = two_stage_optimise(loss, theta0; adam_lr=0.03, adam_iters=adam_iters, lbfgs_iters=lbfgs_iters)
    D = diff_coeff(u.D_raw[1])
    v_prof = [vr_age_ude(u, j, 0.0)[1] for j in 1:N_X]
    pred_fn = (u0, t0, t_end_vec) -> solve_wave_pde_tsit5(u0, (t0, Float64(t_end_vec[end])), t_end_vec, D, vr_age_ude, u)
    return (params=u, D=D, v_profile=v_prof, pred_fn=pred_fn, loss=l, loss0=l0, best_step=bstep)
end

# 6. Wave-PDE-UDE (25 params/pop: 5 mech + 2->4->2 tanh MLP)
function fit_wave_ude(U_train::Matrix{Float64}; rng=MersenneTwister(42), reg_nn=1e-4, reg_D=1e-5,
                      t0_list=SHOOT_T0, H=SHOOT_H, adam_iters=140, lbfgs_iters=100, nn_scale=0.05)
    base = fit_wave_const(U_train; reg_D=reg_D, t0_list=t0_list, H=H)
    nn0 = ComponentArray(W1 = nn_scale .* randn(rng, 8), b1 = zeros(4), W2 = nn_scale .* randn(rng, 8))
    theta0 = ComponentArray(
        v0=copy(base.params.v0), D_raw=copy(base.params.D_raw),
        r0=copy(base.params.r0), Lr_raw=copy(base.params.Lr_raw),
        r_inf=copy(base.params.r_inf), nn=nn0,
    )
    loss = make_multishooting_loss(U_train, vr_ude; reg_nn=reg_nn, reg_D=reg_D, t0_list=t0_list, H=H)
    u, l, bstep, l0 = two_stage_optimise(loss, theta0; adam_lr=0.03, adam_iters=adam_iters, lbfgs_iters=lbfgs_iters)
    D = diff_coeff(u.D_raw[1])
    pred_fn = (u0, t0, t_end_vec) -> solve_wave_pde_tsit5(u0, (t0, Float64(t_end_vec[end])), t_end_vec, D, vr_ude, u)
    return (params=u, D=D, pred_fn=pred_fn, loss=l, loss0=l0, best_step=bstep)
end

# 7. Wave-PDE-Global (104 params across 21 countries = 4.95 eff. params/pop)
function fit_wave_global(U_all_tr::Array{Float64, 3}; rng=MersenneTwister(42),
                         reg_nn::Float64=1e-4, reg_mult::Float64=1e-4, reg_D::Float64=1e-5,
                         adam_iters::Int=120, lbfgs_iters::Int=90, nn_scale::Float64=0.05,
                         t0_list=SHOOT_T0, H::Int=SHOOT_H,
                         adult_mask::Vector{Float64}=W_ADULT, diff_mask::Vector{Float64}=W_DIFF,
                         v_off::Float64=V_OFF_DEFAULT)
    n_c = size(U_all_tr, 3)
    cp0 = zeros(4 * n_c)
    for c in 1:n_c
        off = 4 * (c - 1)
        cp0[off + 1] = inv_softplus(1.0)
        cp0[off + 2] = inv_softplus(1.0)
        cp0[off + 3] = inv_sigmoid(0.08 / 0.5)
        cp0[off + 4] = 0.0
    end
    nn0 = ComponentArray(W1 = nn_scale .* randn(rng, 8), b1 = zeros(4), W2 = nn_scale .* randn(rng, 8))
    theta0 = ComponentArray(c_params=cp0, nn=nn0)
    loss_g, grad_g! = make_global_loss_and_grad(U_all_tr; reg_nn=reg_nn, reg_mult=reg_mult, reg_D=reg_D,
                                                t0_list=t0_list, H=H, adult_mask=adult_mask,
                                                diff_mask=diff_mask, v_off=v_off)
    l0 = Float64(loss_g(theta0))
    best_loss = l0
    best_step = 0
    counter = Ref(0)
    optf = OptimizationFunction((u, p) -> loss_g(u); grad = (G, u, p) -> grad_g!(G, u))
    function cb(state, l)
        counter[] += 1
        if isfinite(l) && l < best_loss
            best_loss = Float64(l)
            best_step = counter[]
        end
        return false
    end
    prob1 = OptimizationProblem(optf, copy(theta0))
    res1 = solve(prob1, OptimizationOptimisers.Adam(0.03); maxiters=adam_iters, callback=cb)
    u1 = all(isfinite, res1.u) ? res1.u : theta0
    l1 = Float64(loss_g(u1))
    prob2 = OptimizationProblem(optf, copy(u1))
    res2 = solve(prob2, OptimizationOptimJL.LBFGS(); maxiters=lbfgs_iters, callback=cb)
    u = u1
    l = l1
    if all(isfinite, res2.u)
        l2 = Float64(loss_g(res2.u))
        if isfinite(l2) && l2 <= l
            u = res2.u
            l = l2
        end
    end
    if l < l0 && best_step == 0
        best_step = 1
    end

    preds_fn = (U_anchor_mat::Matrix{Float64}, t0::Float64, t_end_vec) -> begin
        out = Array{Float64, 3}(undef, N_X, length(t_end_vec), n_c)
        for c in 1:n_c
            off = 4 * (c - 1)
            alpha_c = softplus(u.c_params[off + 1])
            beta_c  = softplus(u.c_params[off + 2])
            D_c     = diff_coeff(u.c_params[off + 3])
            r_inf_c = u.c_params[off + 4]
            vr_c = (prm, j, t) -> begin
                vg, rg = global_vr_base(prm, j, t; v_off=v_off)
                return (min(alpha_c * vg, 1.0), beta_c * rg + r_inf_c)
            end
            out[:, :, c] .= solve_wave_pde_tsit5(U_anchor_mat[:, c], (t0, Float64(t_end_vec[end])), t_end_vec, D_c, vr_c, u.nn;
                                                 adult_mask=adult_mask, diff_mask=diff_mask)
        end
        return out
    end
    mults = [(alpha=softplus(u.c_params[4*(c-1)+1]),
              beta=softplus(u.c_params[4*(c-1)+2]),
              D=diff_coeff(u.c_params[4*(c-1)+3]),
              r_inf=u.c_params[4*(c-1)+4]) for c in 1:n_c]
    return (params=u, mults=mults, preds_fn=preds_fn, loss=l, loss0=l0, best_step=best_step)
end

# Full-lifespan (0..99) actuarial metrics with Gompertz tail closure (100..110 from ages 85..99)
function compute_life_metrics_0_99(mx_0_99::AbstractVector{<:Real}; interest_rate::Float64=0.03)
    mx_full = zeros(111) # ages 0..110
    @inbounds for j in 1:N_X
        mx_full[j] = max(Float64(mx_0_99[j]), 1e-8)
    end
    x_tail = collect(85.0:99.0) .- 99.0
    y_tail = log.(mx_full[86:100])
    xm = mean(x_tail); ym = mean(y_tail)
    slope = sum((x_tail .- xm) .* (y_tail .- ym)) / sum(abs2, x_tail .- xm)
    slope = clamp(slope, 0.04, 0.16)
    base_99 = y_tail[end]
    @inbounds for k in 1:11 # ages 100..110
        mx_full[100 + k] = min(exp(base_99 + slope * k), 2.5)
    end
    # Exact infant a0 = 0.10, adult ax = 0.50
    qx = [x == 0 ? mx_full[1] / (1.0 + 0.9 * mx_full[1]) : 1.0 - exp(-mx_full[x + 1]) for x in 0:110]
    px = clamp.(1.0 .- qx, 0.0, 1.0)
    # Life expectancy at birth e0
    l = 1.0
    e0 = 0.0
    @inbounds for x in 0:109
        ax = x == 0 ? 0.10 : 0.50
        lx_next = l * px[x + 1]
        Lx = lx_next + ax * (l - lx_next)
        e0 += Lx
        l = lx_next
    end
    # Immediate life annuity at age 65 (index 66 => age 65), i = 3%
    surv65 = 1.0
    a65 = 0.0
    v_disc = 1.0 / (1.0 + interest_rate)
    disc = 1.0
    @inbounds for k in 1:45
        surv65 *= px[65 + k]
        disc *= v_disc
        a65 += disc * surv65
    end
    return (e0=e0, a65=a65)
end

function count_adult_inversions(mx_mat::Matrix{Float64})::Int
    # Adult ages 40..99 correspond to row indices 41..100
    cnt = 0
    @inbounds for k in 1:size(mx_mat, 2)
        for j in 41:(N_X - 1)
            if mx_mat[j + 1, k] < mx_mat[j, k]
                cnt += 1
            end
        end
    end
    return cnt
end

# STLSQ SINDy basis for adult wave speed v(x) across ages 40..99
function sindy_wave_basis(ages::AbstractVector{<:Real})::Matrix{Float64}
    m = length(ages)
    Phi = Matrix{Float64}(undef, m, 4)
    @inbounds for j in 1:m
        x = Float64(ages[j])
        xn = x_norm_adult(x)
        Phi[j, 1] = 1.0
        Phi[j, 2] = xn
        Phi[j, 3] = xn * xn
        Phi[j, 4] = exp(-((x - 65.0) / 12.0)^2)
    end
    return Phi
end

function fit_stlsq_wave(ages::AbstractVector{<:Real}, y::Vector{Float64};
                        threshold::Float64=0.02, ridge::Float64=1e-4, max_iter::Int=10)
    Phi = sindy_wave_basis(ages)
    p = size(Phi, 2)
    xi = (Phi' * Phi + ridge * I(p)) \ (Phi' * y)
    active = trues(p)
    for _ in 1:max_iter
        small = (abs.(xi) .< threshold) .& active
        if !any(small); break; end
        active[small] .= false
        if !any(active)
            idx_max = argmax(abs.((Phi' * Phi + ridge * I(p)) \ (Phi' * y)))
            active[idx_max] = true
            fill!(xi, 0.0)
            sub = Phi[:, active]
            xi[active] .= (sub' * sub + ridge * I(1)) \ (sub' * y)
            break
        end
        fill!(xi, 0.0)
        sub = Phi[:, active]
        xi[active] .= (sub' * sub + ridge * I(size(sub, 2))) \ (sub' * y)
    end
    yhat = Phi * xi
    ss_res = sum(abs2, y .- yhat)
    ss_tot = sum(abs2, y .- mean(y))
    r2 = ss_tot > 1e-12 ? 1.0 - ss_res / ss_tot : 1.0
    rmse = sqrt(ss_res / length(y))
    k_eff = count(active)
    n = length(y)
    bic = n * log(max(ss_res / n, 1e-14)) + k_eff * log(n)
    return (xi=xi, active=active, yhat=yhat, r2=r2, rmse=rmse, bic=bic, k=k_eff)
end

function compare_wave_candidates(ages::AbstractVector{<:Real}, y::Vector{Float64}; ridge::Float64=1e-5)
    Phi = sindy_wave_basis(ages)
    n = length(y)
    ss_tot = sum(abs2, y .- mean(y))
    candidates = [
        ("Constant", [1]),
        ("Linear tilt", [1, 2]),
        ("Quadratic", [1, 2, 3]),
        ("Gaussian peak (65)", [1, 4]),
        ("Full STLSQ", Int[]),
    ]
    rows = NamedTuple[]
    for (label, cols) in candidates
        if isempty(cols)
            res = fit_stlsq_wave(ages, y; threshold=0.02, ridge=1e-4)
            push!(rows, (label=label, xi=res.xi, r2=res.r2, rmse=res.rmse, bic=res.bic, k=res.k))
        else
            sub = Phi[:, cols]
            coef = (sub' * sub + ridge * I(length(cols))) \ (sub' * y)
            xi = zeros(4)
            xi[cols] .= coef
            yhat = Phi * xi
            ss_res = sum(abs2, y .- yhat)
            r2 = ss_tot > 1e-12 ? 1.0 - ss_res / ss_tot : 1.0
            rmse = sqrt(ss_res / n)
            bic = n * log(max(ss_res / n, 1e-14)) + length(cols) * log(n)
            push!(rows, (label=label, xi=xi, r2=r2, rmse=rmse, bic=bic, k=length(cols)))
        end
    end
    return rows
end




"""
    whittaker_smooth(y, w, lambda)

Whittaker-Henderson smoother: minimise `sum(w .* (z - y).^2) + lambda * sum(diff(z, 2).^2)`.
Cells with weight 0 (for example zero-death cells at the log floor) are filled in
from their neighbours instead of pulling the curve towards the floor.
"""
function whittaker_smooth(y::AbstractVector{Float64}, w::AbstractVector{Float64}, lambda::Float64)
    n = length(y)
    D = zeros(n - 2, n)
    for i in 1:(n - 2)
        D[i, i] = 1.0; D[i, i + 1] = -2.0; D[i, i + 2] = 1.0
    end
    return (Diagonal(w) + lambda * (D' * D)) \ (w .* y)
end

"""
    make_anchor(U, M_raw, k, method; lambda=10.0)

Starting curve (log rates, ages 0-99) for a forecast from year index `k` of one
population. `method` is `:raw` (the observed curve), `:avg3` (mean of years
k-2..k, ignoring zero-death cells), `:wh` (Whittaker-Henderson smoothing of the
observed curve across ages 2-99) or `:avg3_wh` (both). Ages 0-1 are never
smoothed, because the infant drop is genuine; zero-death cells get weight 0.
"""
function make_anchor(U::AbstractMatrix, M_raw::AbstractMatrix, k::Int, method::Symbol; lambda::Float64=10.0)
    method === :raw && return U[:, k]
    if method in (:avg3, :avg3_wh)
        yrs = (k - 2):k
        base = similar(U, Float64, N_X)
        wts = zeros(N_X)
        for a in 1:N_X
            ok = [j for j in yrs if M_raw[a, j] > 0.0]
            base[a] = isempty(ok) ? U[a, k] : mean(U[a, j] for j in ok)
            wts[a] = isempty(ok) ? 0.0 : 1.0
        end
    else
        base = U[:, k]
        wts = [M_raw[a, k] > 0.0 ? 1.0 : 0.0 for a in 1:N_X]
    end
    method in (:raw, :avg3) && return base
    out = copy(base)
    out[3:end] .= whittaker_smooth(base[3:end], wts[3:end], lambda)
    return out
end


"""Light Whittaker-Henderson smoothing (lambda = 10) of a log-rate curve across ages 2-99, with weights `w`."""
smooth_curve(u::AbstractVector, w::AbstractVector; lambda::Float64=10.0) =
    (z = Vector{Float64}(u); z[3:end] .= whittaker_smooth(z[3:end], Float64.(w[3:end]), lambda); z)

"""
    age_shape(u)

Shape features of a log-rate curve (ages 0-99): the young-adult hump's largest
excess over a straight Gompertz line fitted to ages 40-60, measured over ages
16-30 (`excess`, log units); the age of that maximum (`peak_age`); and the adult
Gompertz slope over ages 40-90 (`slope`).
"""
function age_shape(u::AbstractVector)
    x = Float64.(AGES)
    hump, gomp, adult = 17:31, 41:61, 41:91
    a, b = hcat(ones(length(gomp)), x[gomp]) \ u[gomp]
    excess = u[hump] .- (a .+ b .* x[hump])
    k = argmax(excess)
    slope = (hcat(ones(length(adult)), x[adult]) \ u[adult])[2]
    return (excess=excess[k], peak_age=AGES[hump[k]], slope=slope)
end

"""
    observed_age_shape(U, M, j; trailing=false)

`age_shape` of the observed curve around year index `j`: a three-year average
(centred, clipped to the data, or trailing `j-2:j` when `trailing` so no later
year is used), ignoring zero-death cells, then lightly smoothed.
"""
function observed_age_shape(U::AbstractMatrix, M::AbstractMatrix, j::Int; trailing::Bool=false)
    yrs = trailing ? ((j - 2):j) : (max(1, j - 1):min(size(U, 2), j + 1))
    length(yrs) < 3 && (yrs = (j - 2):j)
    u = [(v = [U[a, k] for k in yrs if M[a, k] > 0.0]; isempty(v) ? U[a, j] : mean(v)) for a in 1:N_X]
    w = [any(M[a, k] > 0.0 for k in yrs) ? 1.0 : 0.0 for a in 1:N_X]
    return age_shape(smooth_curve(u, w))
end

"""
    evaluate_forecast(Up, U_te, M_te_raw)

Holdout metrics for one population's forecast log-rate surface `Up` against the
floored observed log rates `U_te` and raw rates `M_te_raw` (ages x horizons),
computed exactly as in `scripts/run_hmd_benchmark.jl`. Also returns the
per-horizon predicted and observed e0/a65 and the log errors for age-band sums.
"""
function evaluate_forecast(Up::AbstractMatrix, U_te::AbstractMatrix, M_te_raw::AbstractMatrix)
    h_fcst = size(Up, 2)
    Mp = exp.(Up)
    log_err = Up .- U_te
    log_rmse = sqrt(mean(abs2, log_err))
    rw_mse_1e4 = 1e4 * mean(abs2, Mp .- M_te_raw)
    nz_mask = M_te_raw .> 0.0
    rate_mape = 100.0 * mean(abs.(Mp[nz_mask] .- M_te_raw[nz_mask]) ./ M_te_raw[nz_mask])
    mean_log_bias = mean(log_err)
    agg_rate_bias = 100.0 * (sum(Mp) - sum(M_te_raw)) / sum(M_te_raw)
    invs = count_adult_inversions(Mp)
    M_te_fl = exp.(U_te)
    obs_e0 = zeros(h_fcst); obs_a65 = zeros(h_fcst)
    e0_pred = zeros(h_fcst); a65_pred = zeros(h_fcst)
    e0_errs = zeros(h_fcst); a65_errs = zeros(h_fcst)
    for h in 1:h_fcst
        lo = compute_life_metrics_0_99(M_te_fl[:, h])
        lp = compute_life_metrics_0_99(Mp[:, h])
        obs_e0[h], obs_a65[h] = lo.e0, lo.a65
        e0_pred[h], a65_pred[h] = lp.e0, lp.a65
        e0_errs[h] = lp.e0 - lo.e0
        a65_errs[h] = 100.0 * (lp.a65 - lo.a65) / lo.a65
    end
    return (; Mp, log_err, log_rmse, rw_mse_1e4, rate_mape, mean_log_bias, agg_rate_bias,
            e0_mae=mean(abs.(e0_errs)), e0_bias=mean(e0_errs),
            a65_mae=mean(abs.(a65_errs)), a65_bias=mean(a65_errs), invs,
            obs_e0, obs_a65, e0_pred, a65_pred)
end

"""CSV row for `results/per_pop_metrics.csv`, formatted exactly as the benchmark writes it."""
function metrics_line(code, sex, model, npe, ev, runtime_ms, best_step)
    return @sprintf("%s,%s,%s,%.1f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%.2f,%d",
                    code, sex, model, npe, ev.log_rmse, ev.rw_mse_1e4, ev.rate_mape,
                    ev.mean_log_bias, ev.agg_rate_bias, ev.e0_mae, ev.e0_bias,
                    ev.a65_mae, ev.a65_bias, ev.invs, runtime_ms, best_step)
end

"""
    roughness(U; dims=1)

Mean squared second difference of the log-rate surface `U` (ages x years) along
`dims`: `dims=1` measures how wiggly each age profile is, `dims=2` how jumpy each
age's trajectory is from year to year. Zero for profiles linear in age (or time).
"""
function roughness(U::AbstractMatrix; dims::Int=1)
    d2 = diff(diff(U; dims=dims); dims=dims)
    return mean(abs2, d2)
end

const SMOOTHNESS_HEADER = "country,sex,model,rough_age,rough_age_2_39,rough_age_40_99,rough_age_h1,rough_age_h16,rough_time"
const AGE_CURVE_HEADER = "country,sex,year,model,age,u_log"

"""
    smoothness_line(code, sex, model, U)

CSV row of roughness metrics for one population x model forecast surface `U`
(ages 0-99 x forecast years). Age-direction metrics start at age 2 so that the
genuine infant cliff (the age 0 -> 1 drop) is not counted as roughness:
`rough_age` (ages 2-99, all horizons), `rough_age_2_39`, `rough_age_40_99`,
`rough_age_h1` / `rough_age_h16` (ages 2-99 at the first / last horizon) and
`rough_time` (year-to-year, all ages).
"""
function smoothness_line(code, sex, model, U::AbstractMatrix)
    A = U[3:100, :]  # ages 2-99
    return @sprintf("%s,%s,%s,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e", code, sex, model,
                    roughness(A; dims=1), roughness(U[3:40, :]; dims=1),
                    roughness(U[41:100, :]; dims=1), roughness(A[:, 1:1]; dims=1),
                    roughness(A[:, end:end]; dims=1), roughness(U; dims=2))
end

"""CSV rows (one per age and forecast year) of the log-rate surface `U` starting at `year0 + 1`."""
function age_curve_lines(code, sex, model, U::AbstractMatrix; year0::Int=2000)
    return [@sprintf("%s,%s,%d,%s,%d,%.5f", code, sex, year0 + h, model, AGES[a], U[a, h])
            for h in axes(U, 2) for a in axes(U, 1)]
end

"""
    merge_csv(path, drop_col, drop_set, add_lines; header=nothing, prepend=false)

Rewrite the CSV at `path`, dropping data rows whose `drop_col`-th field is in
`drop_set` and adding `add_lines` (before the kept rows if `prepend`, otherwise
after). Lets several scripts own disjoint rows of one results file. If `path`
does not exist, `header` is used as the header line.
"""
function merge_csv(path::AbstractString, drop_col::Int, drop_set::Set{String}, add_lines::Vector{String};
                   header::Union{Nothing,AbstractString}=nothing, prepend::Bool=false)
    existing = isfile(path) ? readlines(path) : String[]
    hdr = isempty(existing) ? header : existing[1]
    hdr === nothing && error("merge_csv: $path does not exist and no header was given")
    kept = String[l for l in @view(existing[2:end])
                  if !isempty(strip(l)) && !(split(l, ",")[drop_col] in drop_set)]
    rows = prepend ? vcat(add_lines, kept) : vcat(kept, add_lines)
    open(path, "w") do io
        println(io, hdr)
        foreach(l -> println(io, l), rows)
    end
    return nothing
end

end # module
