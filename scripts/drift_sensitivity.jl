# Included from FieldAudit after the primary refits. Extend the multiplier
# search for the restricted model, keeping all original candidates eligible.
function extend_grid()
    mf,mm,uf,um = load_hmd_multi(joinpath(root,"data","hmd_21countries_0_99.csv"))
    fits = [split(l,',') for l in readlines(joinpath(results,"pooled_fits.csv"))[2:end]]
    rows = [split(l,',') for l in readlines(joinpath(results,"field_scores.csv"))[2:end]]
    scores = Dict(Tuple(r[1:3]) => r for r in rows if r[4]=="Zero-drift")
    open(joinpath(results,"drift_sensitivity.csv"),"w") do io
        println(io,"sex,seed,country,alpha,beta,D,loss,log_rmse,e0_mae,a65_mape")
        for k in 1:21:length(fits)
            sex,seed = fits[k][1:2]
            U,M = sex == "Female" ? (uf,mf) : (um,mm)
            T = U[:,TRAIN_IDX,:]
            w = parse.(Float64,fits[k][9:end])
            nn = ComponentArray(W1=w[1:8],b1=w[9:12],W2=w[13:20])
            V,R = zeros(100,201),zeros(100,201)
            W.fill_global_tables!(V,R,nn,201)
            for c in eachindex(COUNTRIES)
                key = (sex,seed,COUNTRIES[c])
                original = scores[key]
                a,b,d,_,l = parse.(Float64,original[5:9])
                best = (alpha=a,beta=b,D=d,drift=0.,loss=l)
                for alpha in (2.75,3.,3.5,4.,5.,6.,8.,10.), D in [collect(.025:.025:.475);parse(Float64,fits[k+c-1][7])]
                    loss = beta -> W.country_shooting_sse(T,c,alpha,beta,D,0.,V,R,SHOOT_T0,10)/5000 +
                                   1e-4*((alpha-1)^2+(beta-1)^2)+1e-5*D^2
                    f,p,m = loss(0.),loss(1.),loss(-1.)
                    q = (p+m)/2-f
                    @assert q > 0
                    beta = max(1e-8,(m-p)/(4q))
                    v = f+beta*((p-m)/2+q*beta)
                    if v < best.loss
                        best = (;alpha,beta,D,drift=0.,loss=v)
                    end
                end
                _,ev = forecast(U,M,c,nn,best,nothing)
                println(io,join((key...,best.alpha,best.beta,best.D,best.loss,
                                  ev.log_rmse,ev.e0_mae,ev.a65_mae),','))
            end
        end
    end
end
extend_grid()
