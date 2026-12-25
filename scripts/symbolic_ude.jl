# Distil both pre-link residuals separately. No forecast observations in selection.
isdefined(Main,:MortalityWavePDE) || include(joinpath(@__DIR__,"..","src","MortalityWavePDE.jl"))
module SymbolicUDE
using Main.MortalityWavePDE, ComponentArrays, LinearAlgebra, Statistics
using DifferentiationInterface, FiniteDifferences, ForwardDiff
const W = MortalityWavePDE
const root = dirname(@__DIR__)
const res = joinpath(root,"results")
const terms = ("one","x","s","xx","xs","ss","xxx","xxs","xss","sss")
const models = ("Neural","Velocity","Reaction","Both","Refit","Const")
const train = 0.:0.25:50.
const future = collect(51.:66.)
basis(x,s) = (1.,x,s,x*x,x*s,s*s,x^3,x*x*s,x*s*s,s^3)
design(times) = reduce(vcat,[collect(basis(x,W.t_sat(t)))' for t in times for x in X_NORM])
residual(nn,times,k) = [W.mlp2_2(x,W.t_sat(t),nn)[k] for t in times for x in X_NORM]

# Sequential thresholded least squares path. Drop the smallest standardised
# contribution each time, always refitting the intercept. Retain the simplest
# point within one percentage point of the full library's training R².
function discover(X,y)
    active = collect(1:10)
    scale = vec(std(X;dims=1))
    path = NamedTuple[]
    variance = mean(abs2,y .- mean(y))
    while true
        b = zeros(10)
        b[active] = X[:,active] \ y
        mse = mean(abs2,X*b-y)
        push!(path,(coef=b,rmse=sqrt(mse),r2=1-mse/max(variance,eps()),size=length(active)))
        length(active)==1 && break
        k = argmin(abs.(b[active[2:end]] .* scale[active[2:end]]))
        deleteat!(active,k+1)
    end
    best = last(filter(p -> p.r2 >= path[1].r2-0.01,path))
    return best,path
end

function unpack(row)
    a = parse.(Float64,row[6:end])
    ComponentArray(v0=a[1:1],D_raw=a[2:2],r0=a[3:3],Lr_raw=a[4:4],r_inf=a[5:5],
                   nn=(W1=a[6:13],b1=a[14:17],W2=a[18:25]))
end

# Use a separate callback without neural parameters for both fully symbolic
# models. The constant monomials are absorbed by v0 and r_inf.
function polynomial(p,j,t)
    b = basis(X_NORM[j],W.t_sat(t))
    dv,dr = zero(eltype(p)),zero(eltype(p))
    @inbounds for k in 1:9
        dv += p.v[k]*b[k+1]
        dr += p.r[k]*b[k+1]
    end
    v = min(W.softplus(p.v0[1]+dv),1.)
    r = W.softplus(p.r0[1])*exp(-AGES[j]/(2+28*W.sigmoid(p.Lr_raw[1])))+p.r_inf[1]+0.04*dr
    v,r
end
function substitute(p,v,r)
    ComponentArray(v0=p.v0 .+ v[1],D_raw=copy(p.D_raw),r0=copy(p.r0),
                   Lr_raw=copy(p.Lr_raw),r_inf=p.r_inf .+ 0.04*r[1],v=v[2:end],r=r[2:end])
end
function coldstart()
    ComponentArray(v0=[W.inv_softplus(0.20)],D_raw=[W.inv_sigmoid(0.16)],
        r0=[W.inv_softplus(0.045)],Lr_raw=[W.inv_sigmoid(10/28)],r_inf=[0.],
        v=zeros(9),r=zeros(9))
end
function objective(U,mask)
    loss = W.make_multishooting_loss(U,polynomial;reg_nn=0.)
    function masked(p)
        q = copy(p)
        q .*= mask
        loss(q) + 1e-4*(sum(abs2,q.v)+sum(abs2,q.r))
    end
end
include("ude_adjoint.jl")
function check(X,U)
    truth = [0.2,0.,-0.5,0.,0.8,0.,0.,0.,0.,0.]
    law,_ = discover(X,X*truth)
    @assert law.size==3 && maximum(abs.(law.coef-truth))<1e-10
    mask = trues(23)
    mask[7:3:end] .= false
    f = objective(U,mask)
    evaluate = adjoint_loss(U,mask)
    for shift in (0.,0.012,0.31)
        p = coldstart()
        p .+= shift
        ad = Vector(DifferentiationInterface.gradient(f,AutoForwardDiff(),p))
        fd = Vector(FiniteDifferences.grad(central_fdm(5,1),f,p)[1])
        reverse = zeros(23)
        @assert isapprox(evaluate(Vector(p),reverse),f(p);rtol=1e-11)
        @assert maximum(abs.(ad-reverse)) < 1e-9
        err = abs.(reverse-fd)
        rel = maximum(err ./ max.(abs.(fd),1e-3))
        @assert all(isfinite,ad) && rel<1e-5
        println("Gradient ",shift," abs=",maximum(err)," rel=",rel)
        flush(stdout)
    end
end

function rollout(u,p,vr)
    D = W.diff_coeff(p.D_raw[1])
    P = solve_wave_pde_tsit5(u,(50.,66.),future,D,vr,p)
    tight = solve_wave_pde_tsit5(u,(50.,66.),future,D,vr,p;reltol=1e-10,abstol=1e-12)
    fixed = rk4_wave_rollout(u,50.,16,D,vr,p;n_sub=16)
    delta = maximum(abs.(P-tight))
    rkerr = maximum(abs.(fixed-tight))
    @assert all(isfinite,P) && max(delta,rkerr)<1e-4
    caps = count(first(vr(p,j,t))==1. for j in 1:100 for t in future)
    (;P,delta,rkerr,caps,D)
end
function compare(U,M,nn,sym,fresh,base)
    # Mixed models use exactly one of the two original neural outputs.
    velocity(p,j,t) = (first(polynomial(sym,j,t)),last(W.vr_ude(p,j,t)))
    reaction(p,j,t) = (first(W.vr_ude(p,j,t)),last(polynomial(sym,j,t)))
    u = U[:,51]
    forecasts = (rollout(u,nn,W.vr_ude),rollout(u,nn,velocity),rollout(u,nn,reaction),
                 rollout(u,sym,polynomial),rollout(u,fresh,polynomial),rollout(u,base,W.vr_const))
    map(forecasts) do f
        ev = evaluate_forecast(f.P,U[:,TEST_IDX],M[:,TEST_IDX])
        path = sqrt(mean(abs2,f.P-forecasts[1].P))
        (ev.log_rmse,ev.e0_mae,ev.a65_mae,path,f.delta,f.rkerr,f.caps,f.D)
    end
end

function population(rows,U,M,X,Z)
    tr = U[:,TRAIN_IDX]
    base = fit_wave_const(tr)
    @assert base.best_step>0 && isfinite(base.loss) && all(isfinite,base.params)
    cache = Dict{Tuple,Tuple}()
    paths,scores,refits = IOBuffer(),IOBuffer(),IOBuffer()
    for row in rows
        id = join(row[1:4],',')
        p = unpack(row)
        @assert isapprox(W.make_multishooting_loss(tr,W.vr_ude)(p),parse(Float64,row[5]);rtol=1e-9)
        laws = map(1:2) do k
            y = residual(p.nn,train,k)
            best,path = discover(X,y)
            test = residual(p.nn,future,k)
            for candidate in path
                selected = candidate.size==best.size
                err = selected ? sqrt(mean(abs2,Z*candidate.coef-test)) : ""
                println(paths,join((id,("v","r")[k],Int(selected),candidate.size,candidate.r2,
                                     candidate.rmse,err,candidate.coef...),','))
            end
            best.coef
        end
        sym = substitute(p,laws...)
        mask = vcat(trues(5),sym[6:end] .!= 0)
        fresh,l = get!(cache,Tuple(mask)) do
            refit(tr,mask)
        end
        @assert all(iszero,fresh[.!mask])
        println(refits,join((id,l,count(mask),fresh...),','))
        for (model,metrics) in zip(models,compare(U,M,p,sym,fresh,base.params))
            @assert all(isfinite,metrics)
            println(scores,join((id,model,metrics...),','))
        end
    end
    (String(take!(paths)),String(take!(scores)),String(take!(refits)))
end

function run()
    mf,mm,uf,um = load_hmd_multi(joinpath(root,"data","hmd_21countries_0_99.csv"))
    X,Z = design(train),design(future)
    check(X,uf[:,TRAIN_IDX,1])
    rows = split.(readlines(joinpath(res,"ude_fits.csv"))[2:end],',')
    @assert length(rows)==126
    jobs = [(sex,U,M,c) for (sex,U,M) in (("Female",uf,mf),("Male",um,mm)) for c in eachindex(COUNTRIES)]
    output = Vector{NTuple{3,String}}(undef,length(jobs))
    Threads.@threads :dynamic for i in eachindex(jobs)
        sex,U,M,c = jobs[i]
        subset = filter(r -> r[2]==sex && r[3]==COUNTRIES[c],rows)
        @assert first.(subset)==["1","2","3"]
        output[i] = population(subset,U[:,:,c],M[:,:,c],X,Z)
        println("Completed ",sex," ",COUNTRIES[c])
        flush(stdout)
    end
    headers = ("field,selected,terms,r2,train_rmse,future_rmse,"*join(terms,','),
               "model,log_rmse,e0_mae,a65_mape,path_rmse,tight_error,rk4_error,cap_count,D",
               "loss,n_params,v0,D_raw,r0,Lr_raw,r_inf,"*join(["$k$t" for k in ("v_","r_") for t in terms[2:end]],','))
    for (i,name) in enumerate(("paths","scores","refits"))
        open(joinpath(res,"ude_$name.csv"),"w") do io
            println(io,"start,sex,country,seed,",headers[i])
            for out in output
                print(io,out[i])
            end
        end
    end
end
end
if abspath(PROGRAM_FILE)==@__FILE__
    SymbolicUDE.run()
end
