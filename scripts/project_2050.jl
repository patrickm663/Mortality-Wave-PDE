# Historical projections with no information after 2016.
module Projection
include(joinpath(@__DIR__, "..", "src", "MortalityWavePDE.jl"))
using .MortalityWavePDE, Random, Statistics
const root = dirname(@__DIR__)
const years = 2017:2050

function projections()
    F,M,UF,UM = load_hmd_multi(joinpath(root,"data","hmd_21countries_0_99.csv"))
    open(joinpath(root,"results","projection_history.csv"),"w") do io
        println(io,"country,sex,year,e0,a65")
        for (sex,U) in (("Female",UF),("Male",UM)), c in eachindex(COUNTRIES), y in 1982:2016
            life = compute_life_metrics_0_99(exp.(U[:,y-1949,c]))
            println(io,join((COUNTRIES[c],sex,y,life.e0,life.a65),','))
        end
    end
    paths = Dict{Tuple{String,String},Array{Float64,3}}()
    for (sex,U,seed) in (("Female",UF,42),("Male",UM,142))
        # Same trailing complete decades as in the expanding-origin protocol.
        starts = collect(7:10:57)
        g = fit_wave_global(U;rng=MersenneTwister(seed),t0_list=starts)
        @assert g.best_step > 0 && isfinite(g.loss) && g.loss < g.loss0
        P = g.preds_fn(U[:,end,:],66.0,Float64.(years .- 1950))
        L = fit_li_lee(U[:,first(starts):end,:],length(years)).preds
        @assert size(P) == size(L) == (100,34,21)
        for (name,A) in (("Global",P),("Li-Lee",L))
            @assert all(isfinite,A) && all(x->0<exp(x)<Inf,A)
            paths[name,sex] = cat(U[:,end:end,:],A;dims=2)
        end
    end
    return paths
end

function report(paths)
    open(joinpath(root,"results","projection_2050.csv"),"w") do io
        open(joinpath(root,"results","projection_age_rates.csv"),"w") do rates
            println(io,"model,country,sex,year,e0,a65,inversions,male_below_female_40_99,min_rate,max_rate")
            println(rates,"model,country,sex,year,",join(("m$x" for x in AGES),','))
            for model in ("Global","Li-Lee"), c in eachindex(COUNTRIES), (h,y) in enumerate(2016:2050)
                f = paths[model,"Female"][:,h,c]
                m = paths[model,"Male"][:,h,c]
                crossings = count(m[41:end] .< f[41:end])
                for (sex,u) in (("Female",f),("Male",m))
                    mx = exp.(u)
                    life = compute_life_metrics_0_99(mx)
                    inv = count(<(0),diff(mx[41:end]))
                    @assert 0 < life.e0 < 110 && 0 < life.a65 < 1/0.03
                    key = (model,COUNTRIES[c],sex,y)
                    println(io,join((key...,life.e0,life.a65,inv,crossings,extrema(mx)...),','))
                    if y in (2030,2040,2050)
                        println(rates,join((key...,mx...),','))
                    end
                end
            end
        end
    end
end
report(projections())
end
