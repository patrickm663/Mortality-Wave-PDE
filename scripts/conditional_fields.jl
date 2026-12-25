# Conditional on each trained shared field, refit country parameters with a
# common grid for the neural and distilled velocities. Keep reaction neural.
isdefined(Main, :MortalityWavePDE) || include(joinpath(@__DIR__, "..", "src", "MortalityWavePDE.jl"))
module FieldAudit
using Main.MortalityWavePDE, ComponentArrays, Statistics, LinearAlgebra
const W = MortalityWavePDE
const root = dirname(@__DIR__)
const results = joinpath(root, "results")
const h = 0.05

# For fixed speed and diffusivity the RK stages are affine in beta and drift.
# Recover the exact quadratic including shrinkage, with drift in units of h.
function quadratic(loss)
    l = loss(0.,0.)
    p,m = loss(1.,0.), loss(-1.,0.)
    q,n = loss(0.,h), loss(0.,-h)
    a,b = (p+m)/2-l, (q+n)/2-l
    d,e = (p-m)/2, (q-n)/2
    c = (loss(1.,h)-p-q+l)/2
    @assert a>0 && b>0 && a*b>c*c
    (;l,a,b,c,d,e)
end
function minimum_at(Q, drift=nothing)
    (;l,a,b,c,d,e) = Q
    z = isnothing(drift) ? (c*d-a*e)/(2*(a*b-c*c)) : drift/h
    beta = -(d+2c*z)/(2a)
    if beta < 1e-8
        beta = 1e-8
        isnothing(drift) && (z = -(e+2c*beta)/(2b))
    end
    (loss=l+a*beta^2+b*z^2+2c*beta*z+d*beta+e*z, beta=beta, drift=z*h)
end

# Joint polynomial basis in age and saturating calendar time.
function basis(j,t)
    x,s = W.X_NORM[j], W.t_sat(t)
    (1.,x,s,x*x,x*s,s*s)
end
poly(coef,j,t) = clamp(sum(coef .* basis(j,t)),0.,1.)
function distil(V)
    X = reduce(vcat, [collect(basis(j,(k-1)/4))' for k in axes(V,2) for j in axes(V,1)])
    coef = Tuple(X \ vec(V))
    fitted = [poly(coef,j,(k-1)/4) for j in axes(V,1), k in axes(V,2)]
    @assert all(isfinite,fitted)
    return coef, fitted
end

function refit(U,c,V,R,p,io,key,profile)
    best = (loss=Inf,)
    zero = (loss=Inf,)
    aa = sort(unique([collect(0.10:0.10:2.50);p.alpha]))
    dd = sort(unique([collect(0.025:0.025:0.475);p.D]))
    for alpha in aa
        drifts = collect(-0.10:0.005:0.10)
        surface = fill(Inf,length(drifts))
        row = (loss=Inf,)
        for D in dd
            loss = (beta,r) -> W.country_shooting_sse(U,c,alpha,beta,D,r,V,R,SHOOT_T0,10)/5000 +
                               1e-4*((alpha-1)^2+(beta-1)^2)+1e-5*D^2
            Q = quadratic(loss)
            opt = (;minimum_at(Q)...,alpha,D)
            fix = (;minimum_at(Q,0.)...,alpha,D)
            if alpha == p.alpha && D == p.D
                @assert opt.loss <= loss(p.beta,p.drift)+1e-11
                @assert abs(opt.loss-loss(opt.beta,opt.drift)) < 1e-10
                @assert abs(fix.loss-loss(fix.beta,0.)) < 1e-10
            end
            opt.loss < row.loss && (row=opt)
            fix.loss < zero.loss && (zero=fix)
            if profile
                for (i,r) in enumerate(drifts)
                    surface[i] = min(surface[i],minimum_at(Q,r).loss)
                end
            end
        end
        if profile
            println(io,join((key...,alpha,row.loss,row.beta,row.D,row.drift,surface...),','))
        end
        row.loss < best.loss && (best=row)
    end
    @assert best.loss <= zero.loss+1e-10
    return best,zero
end

function forecast(U,M,c,nn,p,coef)
    vr = function (w,j,t)
        v,r = W.global_vr_base(w,j,t)
        speed = isnothing(coef) ? v : poly(coef,j,t)
        (min(p.alpha*speed,1.),p.beta*r+p.drift)
    end
    P = solve_wave_pde_tsit5(U[:,51,c],(50.,66.),collect(51.:66.),p.D,vr,nn)
    @assert all(isfinite,P)
    if !isnothing(coef)
        tight = solve_wave_pde_tsit5(U[:,51,c],(50.,66.),collect(51.:66.),p.D,vr,nn;
                                     reltol=1e-10,abstol=1e-12)
        fixed = rk4_wave_rollout(U[:,51,c],50.,16,p.D,vr,nn;n_sub=16)
        @assert maximum(abs.(P-tight)) < 1e-4 && maximum(abs.(tight-fixed)) < 1e-4
    end
    ev = evaluate_forecast(P,U[:,TEST_IDX,c],M[:,TEST_IDX,c])
    return P, ev
end

function verify()
    truth = (0.45, 0.12, 0.10, -0.02, 0., 0.)
    field = [poly(truth,j,(k-1)/4) for j in 1:100, k in 1:201]
    fitted, _ = distil(field)
    @assert maximum(abs.(truth .- fitted)) < 1e-10
    loss = (b,r) -> (b-0.7+3r)^2 + (r-0.03)^2
    Q = quadratic(loss)
    @assert abs(minimum_at(Q).loss) < 1e-12 && abs(minimum_at(Q).drift-0.03)<1e-10
    @assert abs(minimum_at(Q,0.).beta-0.7) < 1e-10
end

function run()
    verify()
    mf,mm,uf,um = load_hmd_multi(joinpath(root,"data","hmd_21countries_0_99.csv"))
    rows = [split(l,',') for l in readlines(joinpath(results,"pooled_fits.csv"))[2:end]]
    @assert length(rows) == 126
    open(joinpath(results,"conditional_profiles.csv"),"w") do io
    open(joinpath(results,"field_scores.csv"),"w") do scores
    open(joinpath(results,"field_coefficients.csv"),"w") do fields
        println(io,"sex,seed,country,alpha,loss,beta,D,drift,",join(("r$i" for i in -100:5:100),','))
        println(scores,"sex,seed,country,model,alpha,beta,D,drift,loss,log_rmse,e0_mae,a65_mape,path_rmse")
        println(fields,"sex,seed,constant,x,s,xx,xs,ss,train_r2,future_r2,v40_2000,v99_2000")
        for k in 1:21:length(rows)
            sex,seed = rows[k][1:2]
            U,M = sex == "Female" ? (uf,mf) : (um,mm)
            T = U[:,TRAIN_IDX,:]
            w = parse.(Float64,rows[k][9:end])
            nn = ComponentArray(W1=w[1:8],b1=w[9:12],W2=w[13:20])
            V,R = zeros(100,201),zeros(100,201)
            W.fill_global_tables!(V,R,nn,201)
            coef,A = distil(V)
            future = [first(W.global_vr_base(nn,j,t)) for j in 1:100,t in 51.:66.]
            approx = [poly(coef,j,t) for j in 1:100,t in 51.:66.]
            r2(Y,B) = 1-sum(abs2,Y-B)/sum(abs2,Y.-mean(Y))
            println(fields,join((sex,seed,coef...,r2(V,A),r2(future,approx),V[41,end],V[100,end]),','))
            full = seed in ("42","142")
            for c in eachindex(COUNTRIES)
                row = rows[k+c-1]
                key = (sex,seed,COUNTRIES[c])
                @assert Tuple(row[[1,2,4]]) == key && parse.(Float64,row[9:end]) == w
                alpha,beta,D,drift = parse.(Float64,row[5:8])
                loss = W.country_shooting_sse(T,c,alpha,beta,D,drift,V,R,SHOOT_T0,10)/5000 +
                       1e-4*((alpha-1)^2+(beta-1)^2)+1e-5*D^2
                p = (;alpha,beta,D,drift,loss)
                neural,zero = refit(T,c,V,R,p,io,key,full)
                symbolic,_ = refit(T,c,A,R,p,io,key,false)
                @assert neural.loss <= p.loss+1e-10
                base, _ = forecast(U,M,c,nn,p,nothing)
                for (name,fit,formula) in (("Original",p,nothing),("Neural",neural,nothing),
                                           ("Zero-drift",zero,nothing),("Quadratic",symbolic,coef))
                    P,ev = forecast(U,M,c,nn,fit,formula)
                    println(scores,join((key...,name,fit.alpha,fit.beta,fit.D,fit.drift,fit.loss,
                                      ev.log_rmse,ev.e0_mae,ev.a65_mae,sqrt(mean(abs2,P-base))),','))
                end
            end
            flush(io)
            flush(scores)
            flush(fields)
            println(sex," ",seed," complete")
            flush(stdout)
        end
    end
    end
    end
end
run()
include("drift_sensitivity.jl")
end
