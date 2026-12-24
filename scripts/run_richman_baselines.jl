#!/usr/bin/env julia
include(joinpath(@__DIR__, "..", "src", "MortalityWavePDE.jl"))
using .MortalityWavePDE
using FiniteDifferences
using LinearAlgebra
using Printf
using Random
using Statistics

const ROOT = normpath(joinpath(@__DIR__, ".."))
const DATA_DIR = joinpath(ROOT, "data")
const RES_DIR = joinpath(ROOT, "results")

Mf_raw, Mm_raw, Uf, Um = load_hmd_multi(joinpath(DATA_DIR, "hmd_21countries_0_99.csv"))
const N_C = length(COUNTRIES)
const H_FCST = length(TEST_IDX) # 16 (2001..2016)
const AGE_BANDS = [("0-19", 1:20), ("20-39", 21:40), ("40-64", 41:65), ("65-84", 66:85), ("85-99", 86:100)]
const CASE_STUDIES = Set([("JPN", "Female"), ("USA", "Male"), ("IRL", "Male"), ("BGR", "Male")])

# ==============================================================================
# Fast Adam Optimiser on Flat Vector
# ==============================================================================
function adam_optimise!(theta::Vector{Float64}, loss_and_grad!;
                        lr::Float64=0.015, steps::Int=600,
                        beta1::Float64=0.9, beta2::Float64=0.999, eps::Float64=1e-8)
    n = length(theta)
    m = zeros(n)
    v = zeros(n)
    g = zeros(n)
    l0 = loss_and_grad!(g, theta)
    best_l = l0
    best_step = 0
    best_theta = copy(theta)
    for t in 1:steps
        l = loss_and_grad!(g, theta)
        if isfinite(l) && l < best_l
            best_l = l
            best_step = t
            best_theta .= theta
        end
        if !all(isfinite, g)
            break
        end
        b1t = 1.0 - beta1^t
        b2t = 1.0 - beta2^t
        @inbounds for i in 1:n
            mi = beta1 * m[i] + (1.0 - beta1) * g[i]
            vi = beta2 * v[i] + (1.0 - beta2) * (g[i] * g[i])
            m[i] = mi
            v[i] = vi
            theta[i] -= lr * (mi / b1t) / (sqrt(vi / b2t) + eps)
        end
    end
    # Final check
    lf = loss_and_grad!(g, theta)
    if isfinite(lf) && lf < best_l
        best_l = lf
        best_step = steps
        best_theta .= theta
    end
    theta .= best_theta
    return best_l, best_step, l0
end

# ==============================================================================
# 1. MP-EmbedNet (Adapted from Richman & Wüthrich 2021 DEEP6 embedding + skip)
#    Embeddings (d=4): Country (21x4=84), Sex (2x4=8), Age (100x4=400)
#    Continuous year: t_lin = (t - 25.0) / 25.0 (linear extrapolation!)
#    Input dim: 4+4+4+1 = 13 -> Hidden 32 (tanh): 13*32+32 = 448
#    Output: 32*1 + 1 = 33 + direct skip from 13-dim input: 13
#    Total shared params: 84+8+400+448+33+13 = 986 (23.5 eff. params/pop)
# ==============================================================================
const E_DIM = 4
const E_HID = 32
const E_IN  = 3 * E_DIM + 1 # 13
const E_N_C = N_C
const E_N_S = 2
const E_N_A = N_X

function unpack_embed(th::Vector{Float64})
    i = 1
    Ec = reshape(@view(th[i:(i + E_N_C * E_DIM - 1)]), E_DIM, E_N_C); i += E_N_C * E_DIM
    Es = reshape(@view(th[i:(i + E_N_S * E_DIM - 1)]), E_DIM, E_N_S); i += E_N_S * E_DIM
    Ea = reshape(@view(th[i:(i + E_N_A * E_DIM - 1)]), E_DIM, E_N_A); i += E_N_A * E_DIM
    W1 = reshape(@view(th[i:(i + E_HID * E_IN - 1)]), E_HID, E_IN);   i += E_HID * E_IN
    b1 = @view(th[i:(i + E_HID - 1)]);                                i += E_HID
    W2 = @view(th[i:(i + E_HID - 1)]);                                i += E_HID
    b2 = th[i];                                                       i += 1
    Ws = @view(th[i:(i + E_IN - 1)]);                                 i += E_IN
    @assert i == 987 "Expected 986 params, got $(i-1)"
    return Ec, Es, Ea, W1, b1, W2, b2, Ws
end

function build_embed_dataset(Uf_all, Um_all, years_idx)
    n_y = length(years_idx)
    n = E_N_C * 2 * E_N_A * n_y
    cid = Vector{Int}(undef, n)
    sid = Vector{Int}(undef, n)
    aid = Vector{Int}(undef, n)
    tlin = Vector{Float64}(undef, n)
    y = Vector{Float64}(undef, n)
    idx = 0
    @inbounds for c in 1:E_N_C
        for (s, U_arr) in ((1, Uf_all), (2, Um_all))
            for k in years_idx
                tl = (Float64(k - 1) - 25.0) / 25.0
                for a in 1:E_N_A
                    idx += 1
                    cid[idx] = c
                    sid[idx] = s
                    aid[idx] = a
                    tlin[idx] = tl
                    y[idx] = U_arr[a, k, c]
                end
            end
        end
    end
    return cid, sid, aid, tlin, y
end

function make_embed_loss_and_grad(cid::Vector{Int}, sid::Vector{Int}, aid::Vector{Int},
                                  tlin::Vector{Float64}, y::Vector{Float64};
                                  reg_l2::Float64=1e-4)
    n = length(y)
    inv_n = 1.0 / n
    X = Matrix{Float64}(undef, E_IN, n)
    Z = Matrix{Float64}(undef, E_HID, n)
    dZ = Matrix{Float64}(undef, E_HID, n)
    dX = Matrix{Float64}(undef, E_IN, n)
    yhat = Vector{Float64}(undef, n)
    dy = Vector{Float64}(undef, n)

    function loss_only(th::Vector{Float64})
        Ec, Es, Ea, W1, b1, W2, b2, Ws = unpack_embed(th)
        @inbounds for i in 1:n
            c, s, a = cid[i], sid[i], aid[i]
            for d in 1:E_DIM
                X[d, i] = Ec[d, c]
                X[E_DIM + d, i] = Es[d, s]
                X[2 * E_DIM + d, i] = Ea[d, a]
            end
            X[E_IN, i] = tlin[i]
        end
        mul!(Z, W1, X)
        @inbounds for i in 1:n
            for h in 1:E_HID
                Z[h, i] = tanh(Z[h, i] + b1[h])
            end
        end
        mul!(yhat, transpose(Z), W2)
        sse = 0.0
        @inbounds for i in 1:n
            sk = 0.0
            for d in 1:E_IN
                sk += Ws[d] * X[d, i]
            end
            err = yhat[i] + sk + b2 - y[i]
            sse += err * err
        end
        pen = reg_l2 * (sum(abs2, W1) + sum(abs2, W2) + sum(abs2, Ws))
        return sse * inv_n + pen
    end

    function loss_and_grad!(G::Vector{Float64}, th::Vector{Float64})
        fill!(G, 0.0)
        Ec, Es, Ea, W1, b1, W2, b2, Ws = unpack_embed(th)
        gEc, gEs, gEa, gW1, gb1, gW2, _, gWs = unpack_embed(G)
        @inbounds for i in 1:n
            c, s, a = cid[i], sid[i], aid[i]
            for d in 1:E_DIM
                X[d, i] = Ec[d, c]
                X[E_DIM + d, i] = Es[d, s]
                X[2 * E_DIM + d, i] = Ea[d, a]
            end
            X[E_IN, i] = tlin[i]
        end
        mul!(Z, W1, X)
        @inbounds for i in 1:n
            for h in 1:E_HID
                Z[h, i] = tanh(Z[h, i] + b1[h])
            end
        end
        mul!(yhat, transpose(Z), W2)
        sse = 0.0
        scale = 2.0 * inv_n
        gb2_val = 0.0
        @inbounds for i in 1:n
            sk = 0.0
            for d in 1:E_IN
                sk += Ws[d] * X[d, i]
            end
            err = yhat[i] + sk + b2 - y[i]
            sse += err * err
            dyi = scale * err
            dy[i] = dyi
            gb2_val += dyi
        end
        # Output & bias grads
        mul!(gW2, Z, dy)
        gW2 .+= 2.0 * reg_l2 .* W2
        # b2 index = 84+8+400+448+32+1 = 973
        G[973] = gb2_val
        # Skip weight grad
        mul!(gWs, X, dy)
        gWs .+= 2.0 * reg_l2 .* Ws
        # Hidden backprop: dZ = (W2 * dy') .* (1 - Z.^2)
        @inbounds for i in 1:n
            dyi = dy[i]
            for h in 1:E_HID
                dZ[h, i] = W2[h] * dyi * (1.0 - Z[h, i] * Z[h, i])
            end
        end
        mul!(gW1, dZ, transpose(X))
        gW1 .+= 2.0 * reg_l2 .* W1
        @inbounds for h in 1:E_HID
            s = 0.0
            for i in 1:n
                s += dZ[h, i]
            end
            gb1[h] = s
        end
        # Input grad for embeddings: dX = W1' * dZ + Ws * dy'
        mul!(dX, transpose(W1), dZ)
        @inbounds for i in 1:n
            dyi = dy[i]
            c, s, a = cid[i], sid[i], aid[i]
            for d in 1:E_DIM
                gEc[d, c] += dX[d, i] + Ws[d] * dyi
                gEs[d, s] += dX[E_DIM + d, i] + Ws[E_DIM + d] * dyi
                gEa[d, a] += dX[2 * E_DIM + d, i] + Ws[2 * E_DIM + d] * dyi
            end
        end
        pen = reg_l2 * (sum(abs2, W1) + sum(abs2, W2) + sum(abs2, Ws))
        return sse * inv_n + pen
    end

    return loss_only, loss_and_grad!
end

function predict_embed(th::Vector{Float64}, c::Int, s::Int, years_idx)
    Ec, Es, Ea, W1, b1, W2, b2, Ws = unpack_embed(th)
    n_y = length(years_idx)
    out = Matrix{Float64}(undef, E_N_A, n_y)
    x = Vector{Float64}(undef, E_IN)
    @inbounds for (yi, k) in enumerate(years_idx)
        tl = (Float64(k - 1) - 25.0) / 25.0
        for d in 1:E_DIM
            x[d] = Ec[d, c]
            x[E_DIM + d] = Es[d, s]
        end
        x[E_IN] = tl
        for a in 1:E_N_A
            for d in 1:E_DIM
                x[2 * E_DIM + d] = Ea[d, a]
            end
            val = b2 + dot(Ws, x)
            for h in 1:E_HID
                z = b1[h]
                for d in 1:E_IN
                    z += W1[h, d] * x[d]
                end
                val += W2[h] * tanh(z)
            end
            out[a, yi] = val
        end
    end
    return out
end

# ==============================================================================
# 2. LG-AutoRegNet (Adapted from Perla, Richman, Scognamiglio & Wüthrich 2021)
#    Shallow local-global sliding-window residual network:
#    tau=10 yrs x (2k+1=3) local ages = 30 + [x_norm, sex_ind] = 32 inputs
#    -> 16 tanh hidden (32*16+16 = 528) -> 1 residual delta_u (16+1 = 17)
#    Prediction: u(x, t+1) = u(x, t) + delta_u (skip anchor!)
#    Total shared params: 545 (13.0 eff. params/pop)
# ==============================================================================
const L_WIN = 10
const L_IN  = L_WIN * 3 + 2 # 32
const L_HID = 16

function unpack_lg(th::Vector{Float64})
    W1 = reshape(@view(th[1:(L_HID * L_IN)]), L_HID, L_IN)
    b1 = @view(th[(L_HID * L_IN + 1):(L_HID * L_IN + L_HID)])
    W2 = @view(th[(L_HID * L_IN + L_HID + 1):(L_HID * L_IN + 2 * L_HID)])
    b2 = th[end]
    return W1, b1, W2, b2
end

function build_lg_dataset(Uf_all, Um_all)
    # 1-step-ahead targets for years k = 11..51 (1960..2000), 41 transitions per pop
    n_t_lg = 41
    n = N_C * 2 * N_X * n_t_lg
    X = Matrix{Float64}(undef, L_IN, n)
    anchor = Vector{Float64}(undef, n)
    target = Vector{Float64}(undef, n)
    idx = 0
    @inbounds for c in 1:N_C
        for (g_val, U_arr) in ((0.0, Uf_all), (1.0, Um_all))
            for k in 11:51
                for a in 1:N_X
                    idx += 1
                    col = 0
                    for w in (k - L_WIN):(k - 1)
                        X[col + 1, idx] = U_arr[max(a - 1, 1), w, c]
                        X[col + 2, idx] = U_arr[a, w, c]
                        X[col + 3, idx] = U_arr[min(a + 1, N_X), w, c]
                        col += 3
                    end
                    X[31, idx] = X_NORM[a]
                    X[32, idx] = g_val
                    anchor[idx] = U_arr[a, k - 1, c]
                    target[idx] = U_arr[a, k, c]
                end
            end
        end
    end
    return X, anchor, target
end

function make_lg_loss_and_grad(X::Matrix{Float64}, anchor::Vector{Float64},
                               target::Vector{Float64}; reg_l2::Float64=1e-4)
    n = length(target)
    inv_n = 1.0 / n
    Z = Matrix{Float64}(undef, L_HID, n)
    dZ = Matrix{Float64}(undef, L_HID, n)
    delta = Vector{Float64}(undef, n)
    dy = Vector{Float64}(undef, n)

    function loss_only(th::Vector{Float64})
        W1, b1, W2, b2 = unpack_lg(th)
        mul!(Z, W1, X)
        @inbounds for i in 1:n
            for h in 1:L_HID
                Z[h, i] = tanh(Z[h, i] + b1[h])
            end
        end
        mul!(delta, transpose(Z), W2)
        sse = 0.0
        @inbounds for i in 1:n
            err = (anchor[i] + delta[i] + b2) - target[i]
            sse += err * err
        end
        return sse * inv_n + reg_l2 * (sum(abs2, W1) + sum(abs2, W2))
    end

    function loss_and_grad!(G::Vector{Float64}, th::Vector{Float64})
        fill!(G, 0.0)
        W1, b1, W2, b2 = unpack_lg(th)
        gW1, gb1, gW2, _ = unpack_lg(G)
        mul!(Z, W1, X)
        @inbounds for i in 1:n
            for h in 1:L_HID
                Z[h, i] = tanh(Z[h, i] + b1[h])
            end
        end
        mul!(delta, transpose(Z), W2)
        sse = 0.0
        scale = 2.0 * inv_n
        gb2_val = 0.0
        @inbounds for i in 1:n
            err = (anchor[i] + delta[i] + b2) - target[i]
            sse += err * err
            dyi = scale * err
            dy[i] = dyi
            gb2_val += dyi
        end
        mul!(gW2, Z, dy)
        gW2 .+= 2.0 * reg_l2 .* W2
        G[end] = gb2_val
        @inbounds for i in 1:n
            dyi = dy[i]
            for h in 1:L_HID
                dZ[h, i] = W2[h] * dyi * (1.0 - Z[h, i] * Z[h, i])
            end
        end
        mul!(gW1, dZ, transpose(X))
        gW1 .+= 2.0 * reg_l2 .* W1
        @inbounds for h in 1:L_HID
            s = 0.0
            for i in 1:n
                s += dZ[h, i]
            end
            gb1[h] = s
        end
        return sse * inv_n + reg_l2 * (sum(abs2, W1) + sum(abs2, W2))
    end

    return loss_only, loss_and_grad!
end

function rollout_lg(th::Vector{Float64}, U_hist::Matrix{Float64}, g_val::Float64, h_fcst::Int)
    W1, b1, W2, b2 = unpack_lg(th)
    # Buffer holding last 10 years -> 26 years total
    buf = zeros(N_X, L_WIN + h_fcst)
    buf[:, 1:L_WIN] .= U_hist[:, (end - L_WIN + 1):end]
    x = Vector{Float64}(undef, L_IN)
    @inbounds for h in 1:h_fcst
        k = L_WIN + h
        for a in 1:N_X
            col = 0
            for w in (k - L_WIN):(k - 1)
                x[col + 1] = buf[max(a - 1, 1), w]
                x[col + 2] = buf[a, w]
                x[col + 3] = buf[min(a + 1, N_X), w]
                col += 3
            end
            x[31] = X_NORM[a]
            x[32] = g_val
            d = b2
            for hh in 1:L_HID
                z = b1[hh]
                for d_i in 1:L_IN
                    z += W1[hh, d_i] * x[d_i]
                end
                d += W2[hh] * tanh(z)
            end
            buf[a, k] = clamp(buf[a, k - 1] + d, -15.0, 2.0)
        end
    end
    return buf[:, (L_WIN + 1):end]
end

# ==============================================================================
# Step A: Gradient Verification against Central Finite Differences
# ==============================================================================
println("=== 1. Analytical Gradient Verification vs Central Finite Differences ===")
rng_v = MersenneTwister(99)
# Mini embed check (128 samples, subset of params exercised)
cid_m = rand(rng_v, 1:E_N_C, 64)
sid_m = rand(rng_v, 1:2, 64)
aid_m = rand(rng_v, 1:E_N_A, 64)
tlin_m = randn(rng_v, 64)
y_m = -5.0 .+ randn(rng_v, 64)
th_e0 = 0.05 .* randn(rng_v, 986)
le_fn, ge_fn! = make_embed_loss_and_grad(cid_m, sid_m, aid_m, tlin_m, y_m; reg_l2=1e-4)
ge_buf = zeros(986); ge_fn!(ge_buf, th_e0)
# Check full subset of active indices (embeddings appearing in batch + all network/skip weights)
act_e = sort(unique(vcat(
    vec([((c - 1) * E_DIM + d) for c in cid_m, d in 1:E_DIM]),
    collect(493:986),
)))
max_rel_e = 0.0
worst_e = (0, 0.0, 0.0)
for idx in vcat(act_e[1:min(60, length(act_e))], [1, 10, 85, 93, 493, 550, 700, 941, 972, 973, 974, 986])
    eps_h = 1e-5
    tp = copy(th_e0); tp[idx] += eps_h
    tm = copy(th_e0); tm[idx] -= eps_h
    fd = (le_fn(tp) - le_fn(tm)) / (2.0 * eps_h)
    rel = abs(ge_buf[idx] - fd) / max(abs(fd), 1e-3)
    if rel > max_rel_e
        global max_rel_e = rel
        global worst_e = (idx, ge_buf[idx], fd)
    end
end
@assert isfinite(max_rel_e) && max_rel_e < 1e-6 "MP-EmbedNet grad check failed: rel=$max_rel_e at idx=$(worst_e[1]) (g=$(worst_e[2]), fd=$(worst_e[3]))"
@printf("MP-EmbedNet analytical grad vs central FD: max_rel=%.2e  PASS\n", max_rel_e)

# Mini LG-AutoRegNet check
X_m = randn(rng_v, L_IN, 64) .- 4.0
anc_m = X_m[29, :]
tgt_m = anc_m .- 0.02 .+ 0.05 .* randn(rng_v, 64)
th_l0 = 0.05 .* randn(rng_v, L_HID * L_IN + 2 * L_HID + 1)
ll_fn, gl_fn! = make_lg_loss_and_grad(X_m, anc_m, tgt_m; reg_l2=1e-4)
gl_buf = zeros(length(th_l0)); gl_fn!(gl_buf, th_l0)
max_rel_l = 0.0
worst_l = (0, 0.0, 0.0)
for idx in [1, 17, 100, 250, 512, 513, 528, 529, 540, 544, 545]
    eps_h = 1e-5
    tp = copy(th_l0); tp[idx] += eps_h
    tm = copy(th_l0); tm[idx] -= eps_h
    fd = (ll_fn(tp) - ll_fn(tm)) / (2.0 * eps_h)
    rel = abs(gl_buf[idx] - fd) / max(abs(fd), 1e-3)
    if rel > max_rel_l
        global max_rel_l = rel
        global worst_l = (idx, gl_buf[idx], fd)
    end
end
@assert isfinite(max_rel_l) && max_rel_l < 1e-6 "LG-AutoRegNet grad check failed: rel=$max_rel_l at idx=$(worst_l[1]) (g=$(worst_l[2]), fd=$(worst_l[3]))"
@printf("LG-AutoRegNet analytical grad vs central FD: max_rel=%.2e  PASS\n", max_rel_l)

# ==============================================================================
# Step B: Train Both Controlled Richman-Lineage Baselines on Full 1950-2000
# ==============================================================================
println("\n=== 2. Training MP-EmbedNet (986 shared params, 23.5/pop) ==="); flush(stdout)
cid_tr, sid_tr, aid_tr, tlin_tr, y_tr = build_embed_dataset(Uf, Um, TRAIN_IDX)
_, ge_tr! = make_embed_loss_and_grad(cid_tr, sid_tr, aid_tr, tlin_tr, y_tr; reg_l2=1e-4)
rng_tr = MersenneTwister(42)
th_e = 0.05 .* randn(rng_tr, 986)
# Initialise b2 at mean log mortality for fast convergence
th_e[973] = mean(y_tr)
t0 = time_ns()
l_e, bstep_e, l0_e = adam_optimise!(th_e, ge_tr!; lr=0.02, steps=550)
ms_e = (time_ns() - t0) / 1e6 / (2 * N_C)
@assert bstep_e > 0 "MP-EmbedNet failed to improve"
@printf("  MP-EmbedNet done: loss0=%.5f -> loss=%.5f (best_step=%d, %.1f s total)\n",
        l0_e, l_e, bstep_e, ms_e * 2 * N_C / 1000.0); flush(stdout)

println("\n=== 3. Training LG-AutoRegNet (545 shared params, 13.0/pop) ==="); flush(stdout)
X_lg, anc_lg, tgt_lg = build_lg_dataset(Uf, Um)
_, gl_tr! = make_lg_loss_and_grad(X_lg, anc_lg, tgt_lg; reg_l2=1e-4)
th_l = 0.03 .* randn(MersenneTwister(142), L_HID * L_IN + 2 * L_HID + 1)
th_l[end] = 0.0
t0 = time_ns()
l_l, bstep_l, l0_l = adam_optimise!(th_l, gl_tr!; lr=0.015, steps=500)
ms_l = (time_ns() - t0) / 1e6 / (2 * N_C)
@assert bstep_l > 0 "LG-AutoRegNet failed to improve"
@printf("  LG-AutoRegNet done: loss0=%.5f -> loss=%.5f (best_step=%d, %.1f s total)\n",
        l0_l, l_l, bstep_l, ms_l * 2 * N_C / 1000.0); flush(stdout)

# ==============================================================================
# Step C: Evaluate & Idempotently Merge into Canonical CSVs
# ==============================================================================
new_models = Set(["MP-EmbedNet", "LG-AutoRegNet"])
new_metric_lines = String[]
new_case_lines = String[]
new_smooth_lines = String[]
new_curve_lines = String[]

band_sse_u = Dict((b[1], m) => 0.0 for b in AGE_BANDS, m in new_models)
band_sse_m = Dict((b[1], m) => 0.0 for b in AGE_BANDS, m in new_models)
band_bias_u = Dict((b[1], m) => 0.0 for b in AGE_BANDS, m in new_models)
band_cnt = Dict((b[1], m) => 0 for b in AGE_BANDS, m in new_models)

for (s_id, sex, g_val, M_raw_all, U_all) in ((1, "Female", 0.0, Mf_raw, Uf), (2, "Male", 1.0, Mm_raw, Um))
    for c in 1:N_C
        code = COUNTRIES[c]
        U_te = U_all[:, TEST_IDX, c]
        M_te_raw = M_raw_all[:, TEST_IDX, c]
        M_te_fl = exp.(U_te)
        obs_e0 = zeros(H_FCST)
        obs_a65 = zeros(H_FCST)
        for h in 1:H_FCST
            lm = compute_life_metrics_0_99(M_te_fl[:, h])
            obs_e0[h] = lm.e0
            obs_a65[h] = lm.a65
        end
        pred_e = predict_embed(th_e, c, s_id, TEST_IDX)
        pred_l = rollout_lg(th_l, U_all[:, TRAIN_IDX, c], g_val, H_FCST)
        is_case = (code, sex) in CASE_STUDIES

        for (mname, npe, Up, rtms, bstep) in (
            ("MP-EmbedNet",   23.5, pred_e, ms_e, bstep_e),
            ("LG-AutoRegNet", 13.0, pred_l, ms_l, bstep_l),
        )
            Mp = exp.(Up)
            log_err = Up .- U_te
            push!(new_smooth_lines, smoothness_line(code, sex, mname, Up))
            is_case && append!(new_curve_lines, age_curve_lines(code, sex, mname, Up))
            log_rmse = sqrt(mean(abs2, log_err))
            rw_mse_1e4 = 1e4 * mean(abs2, Mp .- M_te_raw)
            nz_mask = M_te_raw .> 0.0
            rate_mape = 100.0 * mean(abs.(Mp[nz_mask] .- M_te_raw[nz_mask]) ./ M_te_raw[nz_mask])
            mean_log_bias = mean(log_err)
            agg_rate_bias = 100.0 * (sum(Mp) - sum(M_te_raw)) / sum(M_te_raw)
            invs = count_adult_inversions(Mp)

            e0_errs = zeros(H_FCST)
            a65_errs = zeros(H_FCST)
            for h in 1:H_FCST
                lm = compute_life_metrics_0_99(Mp[:, h])
                e0_errs[h] = lm.e0 - obs_e0[h]
                a65_errs[h] = 100.0 * (lm.a65 - obs_a65[h]) / obs_a65[h]
                if is_case
                    push!(new_case_lines, @sprintf("%s,%s,%d,%s,%.6f,%.6f,%.6f,%.6f",
                          code, sex, 2000 + h, mname, obs_e0[h], lm.e0, obs_a65[h], lm.a65))
                end
            end
            push!(new_metric_lines, @sprintf("%s,%s,%s,%.1f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%.2f,%d",
                  code, sex, mname, npe, log_rmse, rw_mse_1e4, rate_mape,
                  mean_log_bias, agg_rate_bias, mean(abs.(e0_errs)), mean(e0_errs),
                  mean(abs.(a65_errs)), mean(a65_errs), invs, rtms, bstep))

            for (blbl, brng) in AGE_BANDS
                band_sse_u[(blbl, mname)] += sum(abs2, log_err[brng, :])
                band_sse_m[(blbl, mname)] += sum(abs2, Mp[brng, :] .- M_te_raw[brng, :])
                band_bias_u[(blbl, mname)] += sum(log_err[brng, :])
                band_cnt[(blbl, mname)] += length(brng) * H_FCST
            end
        end
    end
end

# 1. per_pop_metrics.csv (col 3 = model)
merge_csv(joinpath(RES_DIR, "per_pop_metrics.csv"), 3, new_models, new_metric_lines)
# 2. case_study_curves.csv (col 4 = model)
merge_csv(joinpath(RES_DIR, "case_study_curves.csv"), 4, new_models, new_case_lines)
# 2b. smoothness_metrics.csv (col 3 = model) and forecast_age_curves.csv (col 4 = model)
merge_csv(joinpath(RES_DIR, "smoothness_metrics.csv"), 3, new_models, new_smooth_lines;
          header=SMOOTHNESS_HEADER)
merge_csv(joinpath(RES_DIR, "forecast_age_curves.csv"), 4, new_models, new_curve_lines;
          header=AGE_CURVE_HEADER)
# 3. age_band_metrics.csv (col 2 = model)
new_band_lines = String[]
for (blbl, _) in AGE_BANDS
    for mname in ("MP-EmbedNet", "LG-AutoRegNet")
        n = band_cnt[(blbl, mname)]
        push!(new_band_lines, @sprintf("%s,%s,%d,%.6f,%.6f,%.6f",
              blbl, mname, n,
              sqrt(band_sse_u[(blbl, mname)] / n),
              1e4 * band_sse_m[(blbl, mname)] / n,
              band_bias_u[(blbl, mname)] / n))
    end
end
merge_csv(joinpath(RES_DIR, "age_band_metrics.csv"), 2, new_models, new_band_lines)

# 4. Append verification checks idempotently
ver_drop = Set(["AD_MP_EmbedNet_analytical", "AD_LG_AutoRegNet_analytical"])
ver_add = [
    @sprintf("AD_MP_EmbedNet_analytical,max_rel_err,%.6e,1e-6,PASS", max_rel_e),
    @sprintf("AD_LG_AutoRegNet_analytical,max_rel_err,%.6e,1e-6,PASS", max_rel_l),
]
merge_csv(joinpath(RES_DIR, "verification_summary.csv"), 1, ver_drop, ver_add)

println("RICHMAN_BASELINES_OK")
