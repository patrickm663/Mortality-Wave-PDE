# Fixed protocol across five expanding training samples, plus mask ablations.
module Revision
include(joinpath(@__DIR__, "..", "src", "MortalityWavePDE.jl"))
using .MortalityWavePDE, Random, Statistics, LinearAlgebra
const root = dirname(@__DIR__)

# Issue at the start of the first forecast year. End-of-year payments.
function annuity(U)
    hazards = [exp(U[65+k,k]) for k in 1:15]
    sum(exp.(-cumsum(hazards)) ./ (1.03 .^ (1:15)))
end

function record(io, year, sex, c, model, P, U, M, k)
    @assert size(P) == (100,16) && all(isfinite,P)
    T = U[:,k+1:k+16,c]
    e = evaluate_forecast(P,T,M[:,k+1:k+16,c])
    obs = annuity(T)
    hump = age_shape(P[:,end]).excess - observed_age_shape(U[:,:,c], M[:,:,c], k+16; trailing=true).excess
    values = (e.log_rmse,e.e0_mae,e.a65_mae,obs,annuity(P),100*(annuity(P)/obs-1),
              roughness(P[41:end,:])/roughness(T[41:end,:]),hump,e.invs)
    @assert all(isfinite,values)
    println(io,join((year,sex,COUNTRIES[c],model,values...),','))
end

function run()
    F,M,UF,UM = load_hmd_multi(joinpath(root,"data","hmd_21countries_0_99.csv"))
    @assert isapprox(annuity(fill(log(0.02),100,16)),sum(exp(-0.02*k)/1.03^k for k in 1:15))
    open(joinpath(root,"results","revision_per_pop.csv"),"w") do io
        println(io,"origin,sex,country,model,log_rmse,e0_mae,a65_mae_pct,observed_temp,predicted_temp,temp_bias_pct,rough_ratio,hump_error,inversions")
        for year in (2000,1980,1985,1990,1995), (sex,U,R,seed) in (("Female",UF,F,42),("Male",UM,M,142))
            k = year-1949
            train = U[:,1:k,:]
            starts = reverse(collect(k-10:-10:1))
            @assert last(starts)+10 == k
            ll = fit_li_lee(train,16)
            anchor = U[:,k,:]
            wh = hcat([make_anchor(U[:,1:k,c],R[:,1:k,c],k,:wh;lambda=10.0) for c in eachindex(COUNTRIES)]...)
            for c in eachindex(COUNTRIES)
                P = ll.preds[:,:,c]
                record(io,year,sex,c,"Li-Lee",P,U,R,k)
                record(io,year,sex,c,"Li-Lee-WH",jump_off(P,ll.fitted_last[:,c],wh[:,c]),U,R,k)
                record(io,year,sex,c,"Naive",repeat(anchor[:,c],1,16),U,R,k)
                # OLS adult displacement of a fixed log-linear Gompertz line.
                # Keep the age-smoothed starting shape and extrapolate its level.
                times = collect(1:k) .- (k+1)/2
                levels = vec(mean(train[41:end,:,c];dims=1))
                trend = dot(times,levels)/sum(abs2,times)
                shift = repeat(wh[:,c],1,16)
                shift[41:end,:] .+= trend .* (1:16)'
                record(io,year,sex,c,"Adult-shift",shift,U,R,k)
            end
            variants = year == 2000 ? ("Global","No-D","No-v") : ("Global",)
            for model in variants
                g = fit_wave_global(train;rng=MersenneTwister(seed),t0_list=starts,
                      adult_mask=model=="No-v" ? zeros(100) : W_ADULT,
                      diff_mask=model=="No-D" ? zeros(100) : W_DIFF)
                @assert g.best_step > 0 && isfinite(g.loss) && g.loss < g.loss0
                for (name,A) in ((model,anchor),("Global-WH",wh))
                    name=="Global-WH" && model!="Global" && continue
                    P = g.preds_fn(A,Float64(k-1),collect(Float64(k):k+15))
                    for c in eachindex(COUNTRIES)
                        record(io,year,sex,c,name,P[:,:,c],U,R,k)
                    end
                end
                flush(io)
                println(year," ",sex," ",model," OK")
                flush(stdout)
            end
        end
    end
end
run()
end
