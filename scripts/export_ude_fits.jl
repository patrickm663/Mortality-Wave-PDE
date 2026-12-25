# Independent UDEs. The first start matches run_hmd_benchmark.jl for each sex.
isdefined(Main,:MortalityWavePDE) || include(joinpath(@__DIR__,"..","src","MortalityWavePDE.jl"))
using .MortalityWavePDE, Random, LinearAlgebra

function export_udes()
    root = dirname(@__DIR__)
    _, _, uf, um = load_hmd_multi(joinpath(root,"data","hmd_21countries_0_99.csv"))
    jobs = [(s,sex,U,c) for s in 1:3 for (sex,U) in (("Female",uf),("Male",um))
            for c in eachindex(COUNTRIES)]
    rows = Vector{String}(undef,length(jobs))
    guard = ReentrantLock()
    open(joinpath(root,"results","ude_fits.csv"),"w") do io
        println(io,"start,sex,country,seed,loss,v0,D_raw,r0,Lr_raw,r_inf,",join(("w$i" for i in 1:20),','))
        next = Ref(1)
        Threads.@threads :dynamic for i in eachindex(jobs)
            s,sex,U,c = jobs[i]
            seed = 42+c+10000*(s-1)
            fit = fit_wave_ude(U[:,TRAIN_IDX,c]; rng=MersenneTwister(seed),
                               adam_iters=120,lbfgs_iters=90)
            @assert fit.best_step > 0 && isfinite(fit.loss) && fit.loss < fit.loss0
            @assert all(isfinite,fit.params)
            lock(guard) do
                rows[i] = join((s,sex,COUNTRIES[c],seed,fit.loss,fit.params...),',')
                while next[] <= length(rows) && isassigned(rows,next[])
                    println(io,rows[next[]])
                    next[] += 1
                end
                flush(io)
                println("Finished fit ",i)
                flush(stdout)
            end
        end
    end
end
export_udes()
