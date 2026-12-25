# Keep the first three prespecified starts per sex for paired field experiments.
isdefined(Main, :MortalityWavePDE) || include(joinpath(@__DIR__, "..", "src", "MortalityWavePDE.jl"))
using .MortalityWavePDE, Random

function export_fits()
    root = dirname(@__DIR__)
    _, _, uf, um = load_hmd_multi(joinpath(root,"data","hmd_21countries_0_99.csv"))
    open(joinpath(root,"results","pooled_fits.csv"),"w") do io
        println(io,"sex,seed,loss,country,alpha,beta,D,drift,",join(("w$i" for i in 1:20),','))
        for (f,m) in ((42,142),(10037,10038),(10074,10075))
            for (sex,U,seed) in (("Female",uf,f),("Male",um,m))
                g = fit_wave_global(U[:,TRAIN_IDX,:];rng=MersenneTwister(seed))
                @assert g.best_step > 0 && isfinite(g.loss) && g.loss < g.loss0
                @assert all(isfinite,g.params)
                for (country,p) in zip(COUNTRIES,g.mults)
                    println(io,join((sex,seed,g.loss,country,p.alpha,p.beta,p.D,p.r_inf,g.params.nn...),','))
                end
                flush(io)
                println(sex," ",seed," done")
                flush(stdout)
            end
        end
    end
end
export_fits()
