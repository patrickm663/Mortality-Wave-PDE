#!/usr/bin/env julia
include(joinpath(@__DIR__, "..", "src", "MortalityWavePDE.jl"))
using .MortalityWavePDE
using ComponentArrays
using Optimization
using OptimizationOptimJL
using Printf
using Random
using SciMLBase
using Statistics

const ROOT = normpath(joinpath(@__DIR__, ".."))
const DATA_DIR = joinpath(ROOT, "data")
const RES_DIR = joinpath(ROOT, "results")
mkpath(RES_DIR)

Mf_raw, Mm_raw, Uf, Um = load_hmd_multi(joinpath(DATA_DIR, "hmd_21countries_0_99.csv"))
const N_C = length(COUNTRIES)
const H_FCST = length(TEST_IDX)       # 16 (2001..2016)
const T_FCST = collect(51.0:66.0)     # t = 51..66 => years 2001..2016
const AGE_BANDS = [("0-19", 1:20), ("20-39", 21:40), ("40-64", 41:65), ("65-84", 66:85), ("85-99", 86:100)]
const CASE_STUDIES = Set([("JPN", "Female"), ("USA", "Male"), ("IRL", "Male"), ("BGR", "Male")])

# Warm up JIT before timing comparisons
let U0 = Uf[:, TRAIN_IDX, 1]
    _ = fit_lee_carter(U0, H_FCST)
    _ = fit_blackbox_mlp(U0)
    _ = fit_wave_const(U0)
end
println("JIT warm-up complete.")

metrics_io = open(joinpath(RES_DIR, "per_pop_metrics.csv"), "w")
println(metrics_io, "country,sex,model,n_params_eff,log_rmse,rw_mse_1e4,rate_mape,mean_log_bias,agg_rate_bias_pct,e0_mae,e0_bias,a65_mae_pct,a65_bias_pct,adult_inversions,runtime_ms,best_step")

case_io = open(joinpath(RES_DIR, "case_study_curves.csv"), "w")
println(case_io, "country,sex,year,model,e0_obs,e0_pred,a65_obs,a65_pred")

gw_io = open(joinpath(RES_DIR, "global_wave_profiles.csv"), "w")
println(gw_io, "sex,age,v_1960,v_1980,v_2000,v_2016,v_sindy_2000,r_1960,r_2000")

cm_io = open(joinpath(RES_DIR, "country_wave_multipliers.csv"), "w")
println(cm_io, "country,sex,alpha_wave,beta_sink,D_global,r_inf_global,v0_const,D_const,r0_const,Lr_const,r_inf_const")

sindy_io = open(joinpath(RES_DIR, "sindy_wave_laws.csv"), "w")
println(sindy_io, "sex,candidate,k_terms,c_const,c_x,c_x2,c_gauss65,r2,rmse,bic")

prof_io = open(joinpath(RES_DIR, "profile_identifiability.csv"), "w")
smooth_io = open(joinpath(RES_DIR, "smoothness_metrics.csv"), "w")
println(smooth_io, SMOOTHNESS_HEADER)
curve_io = open(joinpath(RES_DIR, "forecast_age_curves.csv"), "w")
println(curve_io, AGE_CURVE_HEADER)
println(prof_io, "country,sex,grid_idx,v0_fixed,loss,delta_loss,classification")

# Accumulators for age-band metrics across all 42 populations
model_names = ["Naive-Last", "LC-Full", "LC-Recent", "Li-Lee", "BlackBox-MLP",
               "Wave-PDE-Const", "Wave-PDE-UDE", "Wave-PDE-Global"]
band_sse_u = Dict((b[1], m) => 0.0 for b in AGE_BANDS, m in model_names)
band_sse_m = Dict((b[1], m) => 0.0 for b in AGE_BANDS, m in model_names)
band_bias_u = Dict((b[1], m) => 0.0 for b in AGE_BANDS, m in model_names)
band_cnt = Dict((b[1], m) => 0 for b in AGE_BANDS, m in model_names)

# Track exact ground-truth adult inversions in test period
gt_inversions_total = 0
prof_interior = 0
prof_lower = 0
prof_upper = 0

for (sex, M_raw_all, U_all) in [("Female", Mf_raw, Uf), ("Male", Mm_raw, Um)]
    U_tr_all = U_all[:, TRAIN_IDX, :]
    U_anc_mat = U_all[:, 51, :] # exact observed 2000 curve (t=50)

    # Multi-population models fitted once per sex across all 21 countries
    t0 = time_ns()
    ll_fit = fit_li_lee(U_tr_all, H_FCST)
    ms_ll = (time_ns() - t0) / 1e6 / N_C

    @printf("\nFitting Wave-PDE-Global for %s (21 countries jointly)...\n", sex); flush(stdout)
    t0 = time_ns()
    gl_fit = fit_wave_global(U_tr_all; rng=MersenneTwister(sex == "Female" ? 42 : 142),
                             reg_nn=1e-4, reg_mult=1e-4, reg_D=1e-5,
                             adam_iters=120, lbfgs_iters=90, nn_scale=0.05)
    ms_gl = (time_ns() - t0) / 1e6 / N_C
    @assert gl_fit.best_step > 0 "Wave-PDE-Global failed to improve for $sex"
    gl_preds = gl_fit.preds_fn(U_anc_mat, 50.0, T_FCST)
    @printf("  Wave-PDE-Global %s done: loss0=%.5f -> loss=%.5f (best_step=%d, %.1f s total)\n",
            sex, gl_fit.loss0, gl_fit.loss, gl_fit.best_step, ms_gl * N_C / 1000.0); flush(stdout)

    # Save global wave field profiles & SINDy discovery on adult ages 40..99
    v_1960 = [global_wave_field(gl_fit.params.nn, j, 10.0)[1] for j in 1:N_X]
    v_1980 = [global_wave_field(gl_fit.params.nn, j, 30.0)[1] for j in 1:N_X]
    v_2000 = [global_wave_field(gl_fit.params.nn, j, 50.0)[1] for j in 1:N_X]
    v_2016 = [global_wave_field(gl_fit.params.nn, j, 66.0)[1] for j in 1:N_X]
    r_1960 = [global_wave_field(gl_fit.params.nn, j, 10.0)[2] for j in 1:N_X]
    r_2000 = [global_wave_field(gl_fit.params.nn, j, 50.0)[2] for j in 1:N_X]
    adult_idx = 41:100
    s_gl = fit_stlsq_wave(AGES[adult_idx], v_2000[adult_idx]; threshold=0.02, ridge=1e-4)
    for j in 1:N_X
        vs_val = j >= 41 ? s_gl.yhat[j - 40] : NaN
        if j >= 41
            @printf(gw_io, "%s,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                    sex, AGES[j], v_1960[j], v_1980[j], v_2000[j], v_2016[j], vs_val, r_1960[j], r_2000[j])
        else
            @printf(gw_io, "%s,%d,%.6f,%.6f,%.6f,%.6f,,%.6f,%.6f\n",
                    sex, AGES[j], v_1960[j], v_1980[j], v_2000[j], v_2016[j], r_1960[j], r_2000[j])
        end
    end
    for row in compare_wave_candidates(AGES[adult_idx], v_2000[adult_idx])
        @printf(sindy_io, "%s,\"%s\",%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f\n",
                sex, row.label, row.k, row.xi[1], row.xi[2], row.xi[3], row.xi[4],
                row.r2, row.rmse, row.bic)
    end

    # Country-by-country fits & evaluation
    for c in 1:N_C
        code = COUNTRIES[c]
        U_tr = U_all[:, TRAIN_IDX, c]
        U_rec = U_all[:, 26:51, c] # 1975..2000 (26 yr)
        u_anc = U_all[:, 51, c]
        U_te = U_all[:, TEST_IDX, c]
        M_te_raw = M_raw_all[:, TEST_IDX, c]
        M_te_fl = exp.(U_te)
        global gt_inversions_total += count_adult_inversions(M_te_fl)

        # 1. Naive-Last
        t0 = time_ns()
        pred_naive = repeat(u_anc, 1, H_FCST)
        ms_naive = (time_ns() - t0) / 1e6

        # 2. LC-Full
        t0 = time_ns()
        lc_f = fit_lee_carter(U_tr, H_FCST)
        ms_lcf = (time_ns() - t0) / 1e6

        # 3. LC-Recent (1975..2000)
        t0 = time_ns()
        lc_r = fit_lee_carter(U_rec, H_FCST)
        ms_lcr = (time_ns() - t0) / 1e6

        # 4. Li-Lee
        pred_ll = ll_fit.preds[:, :, c]

        # 5. BlackBox-MLP (33 params)
        t0 = time_ns()
        bb = fit_blackbox_mlp(U_tr; rng=MersenneTwister(42 + c), reg_nn=1e-4)
        pred_bb = bb.pred_fn(T_FCST)
        ms_bb = (time_ns() - t0) / 1e6
        @assert bb.best_step > 0 "BlackBox-MLP failed on $code $sex"

        # 6. Wave-PDE-Const (5 params)
        t0 = time_ns()
        wc = fit_wave_const(U_tr; reg_D=1e-5)
        pred_wc = wc.pred_fn(u_anc, 50.0, T_FCST)
        ms_wc = (time_ns() - t0) / 1e6
        @assert wc.best_step > 0 "Wave-PDE-Const failed on $code $sex"

        # 7. Wave-PDE-UDE (25 params)
        t0 = time_ns()
        wu = fit_wave_ude(U_tr; rng=MersenneTwister(42 + c), reg_nn=1e-4, reg_D=1e-5,
                          adam_iters=120, lbfgs_iters=90, nn_scale=0.05)
        pred_wu = wu.pred_fn(u_anc, 50.0, T_FCST)
        ms_wu = (time_ns() - t0) / 1e6
        @assert wu.best_step > 0 "Wave-PDE-UDE failed on $code $sex"

        # 8. Wave-PDE-Global (104/21 = 4.95 eff. params/pop)
        pred_gl = gl_preds[:, :, c]

        # Save multipliers
        mc = gl_fit.mults[c]
        @printf(cm_io, "%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                code, sex, mc.alpha, mc.beta, mc.D, mc.r_inf,
                wc.v0, wc.D, wc.r0, wc.Lr, wc.r_inf)

        # Precompute observed e0 & a65 on test period
        obs_e0 = zeros(H_FCST)
        obs_a65 = zeros(H_FCST)
        for h in 1:H_FCST
            lm = compute_life_metrics_0_99(M_te_fl[:, h])
            obs_e0[h] = lm.e0
            obs_a65[h] = lm.a65
        end

        # Case-study historical observed e0/a65 (1990..2000)
        is_case = (code, sex) in CASE_STUDIES
        println(smooth_io, smoothness_line(code, sex, "Observed", U_te))
        is_case && foreach(l -> println(curve_io, l), age_curve_lines(code, sex, "Observed", U_te))
        if is_case
            for k in 41:51
                lm = compute_life_metrics_0_99(exp.(U_all[:, k, c]))
                @printf(case_io, "%s,%s,%d,Observed,%.6f,%.6f,%.6f,%.6f\n",
                        code, sex, 1949 + k, lm.e0, lm.e0, lm.a65, lm.a65)
            end
        end

        # Effective parameter counts per population:
        # Li-Lee: global (202/21=9.6) + country (100 ax + 100 bx + 2 AR1 = 202) -> 211.6 (note in table!)
        specs = [
            ("Naive-Last",      0.0,   pred_naive, ms_naive, 1),
            ("LC-Full",         202.0, lc_f.pred,  ms_lcf,   1),
            ("LC-Recent",       202.0, lc_r.pred,  ms_lcr,   1),
            ("Li-Lee",          211.6, pred_ll,    ms_ll,    1),
            ("BlackBox-MLP",    33.0,  pred_bb,    ms_bb,    bb.best_step),
            ("Wave-PDE-Const",  5.0,   pred_wc,    ms_wc,    wc.best_step),
            ("Wave-PDE-UDE",    25.0,  pred_wu,    ms_wu,    wu.best_step),
            ("Wave-PDE-Global", 5.0,   pred_gl,    ms_gl,    gl_fit.best_step),
        ]

        for (mname, npe, Up, rtms, bstep) in specs
            Mp = exp.(Up)
            println(smooth_io, smoothness_line(code, sex, mname, Up))
            is_case && foreach(l -> println(curve_io, l), age_curve_lines(code, sex, mname, Up))
            log_err = Up .- U_te
            log_rmse = sqrt(mean(abs2, log_err))
            rw_mse_1e4 = 1e4 * mean(abs2, Mp .- M_te_raw)
            # Exclude exact zero raw cells from relative MAPE denominator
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
                    @printf(case_io, "%s,%s,%d,%s,%.6f,%.6f,%.6f,%.6f\n",
                            code, sex, 2000 + h, mname, obs_e0[h], lm.e0, obs_a65[h], lm.a65)
                end
            end

            @printf(metrics_io, "%s,%s,%s,%.1f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%.2f,%d\n",
                    code, sex, mname, npe, log_rmse, rw_mse_1e4, rate_mape,
                    mean_log_bias, agg_rate_bias, mean(abs.(e0_errs)), mean(e0_errs),
                    mean(abs.(a65_errs)), mean(a65_errs), invs, rtms, bstep)

            # Accumulate age-band stats
            for (blbl, brng) in AGE_BANDS
                band_sse_u[(blbl, mname)] += sum(abs2, log_err[brng, :])
                band_sse_m[(blbl, mname)] += sum(abs2, Mp[brng, :] .- M_te_raw[brng, :])
                band_bias_u[(blbl, mname)] += sum(log_err[brng, :])
                band_cnt[(blbl, mname)] += length(brng) * H_FCST
            end
        end

        # 1D Profile-Likelihood Audit on v0_c under Wave-PDE-Const (15-pt grid in [0.01, 0.50])
        base_loss = MortalityWavePDE.make_multishooting_loss(U_tr, MortalityWavePDE.vr_const; reg_nn=0.0, reg_D=1e-5)
        v_grid = collect(range(0.01, 0.50; length=15))
        v_losses = zeros(15)
        for (gi, vf) in enumerate(v_grid)
            vr_fix = log(expm1(vf))
            function pl_v(u, _)
                th = ComponentArray(v0=[vr_fix], D_raw=[u[1]], r0=[u[2]], Lr_raw=[u[3]], r_inf=[u[4]])
                return base_loss(th)
            end
            u0_p = [wc.params.D_raw[1], wc.params.r0[1], wc.params.Lr_raw[1], wc.params.r_inf[1]]
            optf = OptimizationFunction(pl_v, Optimization.AutoForwardDiff())
            prob = OptimizationProblem(optf, copy(u0_p))
            res = solve(prob, OptimizationOptimJL.LBFGS(); maxiters=45)
            v_losses[gi] = isfinite(res.objective) ? res.objective : pl_v(u0_p, nothing)
        end
        lv_min = minimum(v_losses)
        iv_min = argmin(v_losses)
        cls = if iv_min == 1
            global prof_lower += 1
            "lower_boundary"
        elseif iv_min == 15
            global prof_upper += 1
            "upper_boundary"
        else
            global prof_interior += 1
            "interior_minimum"
        end
        for gi in 1:15
            @printf(prof_io, "%s,%s,%d,%.6f,%.8e,%.8e,%s\n",
                    code, sex, gi, v_grid[gi], v_losses[gi], v_losses[gi] - lv_min, cls)
        end
        @printf("  [%2d/21] %s %-6s | Const v0=%.3f | Global alpha=%.2f | prof=%s\n",
                c, code, sex, wc.v0, mc.alpha, cls); flush(stdout)
    end
end

close(metrics_io)
close(case_io)
close(gw_io)
close(cm_io)
close(sindy_io)
close(prof_io)
close(smooth_io)
close(curve_io)

# Write age-band summary CSV
open(joinpath(RES_DIR, "age_band_metrics.csv"), "w") do io
    println(io, "age_band,model,n_cells,log_rmse,rw_mse_1e4,mean_log_bias")
    for (blbl, _) in AGE_BANDS
        for mname in model_names
            n = band_cnt[(blbl, mname)]
            @printf(io, "%s,%s,%d,%.6f,%.6f,%.6f\n",
                    blbl, mname, n,
                    sqrt(band_sse_u[(blbl, mname)] / n),
                    1e4 * band_sse_m[(blbl, mname)] / n,
                    band_bias_u[(blbl, mname)] / n)
        end
    end
end

@printf("\nProfile audit (42 pops): interior=%d (%.1f%%), lower=%d (%.1f%%), upper=%d (%.1f%%)\n",
        prof_interior, 100 * prof_interior / 42,
        prof_lower, 100 * prof_lower / 42,
        prof_upper, 100 * prof_upper / 42)
@printf("Ground-truth adult (40-99) inversions (2001-2016): %d / %d\n",
        gt_inversions_total, 42 * 16 * 59)
println("BENCHMARK_OK")
