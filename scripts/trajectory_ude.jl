# Compare selection rules on identical training-only polynomial paths.
isdefined(Main,:SymbolicUDE) || include(joinpath(@__DIR__,"symbolic_ude.jl"))
module TrajectoryUDE
using Main.MortalityWavePDE, Statistics
const S = Main.SymbolicUDE
const W = MortalityWavePDE

function candidates(rows,field)
    path = sort(filter(r -> r[5]==field,rows);by=r -> parse(Int,r[7]))
    @assert parse.(Int,getindex.(path,7)) == collect(1:10)
    # Only the original selection flag, sizes and coefficients are needed.
    [parse.(Float64,r[11:20]) for r in path],only(findall(r -> r[6]=="1",path))
end

function select_pairs(tr,p,rows)
    @assert size(tr)==(100,51)
    v,i0 = candidates(rows,"v")
    r,j0 = candidates(rows,"r")
    D = W.diff_coeff(p.D_raw[1])
    # Velocity and reaction are separable. Cache ten tables of each on all
    # RK4 stage dates, then integrate the 100 pairings against observed rates.
    tables = map(1:10) do k
        q = S.substitute(p,v[k],r[k])
        cells = [S.polynomial(q,j,t) for j in 1:100,t in S.train]
        first.(cells),last.(cells)
    end
    U = reshape(tr,100,51,1)
    loss = [W.country_shooting_sse(U,1,1.,1.,D,0.,tables[i][1],tables[j][2],
                                    SHOOT_T0,SHOOT_H)/5000 for i in 1:10,j in 1:10]
    @assert all(isfinite,loss)
    pairs = [(i,j) for i in 1:10 for j in 1:10]
    rank(pair) = (sqrt(loss[pair...]),sum(pair),pair[1])
    matched = argmin(rank,filter(pair -> sum(pair)==i0+j0,pairs))
    free = argmin(rank,pairs)
    rules = (Field=(i0,j0),Matched=matched,Free=free,Full=(10,10))
    @assert rank(free) <= rank(matched) <= rank((i0,j0))
    # Cross-check the accelerated tables against the original PDE objective.
    objective = W.make_multishooting_loss(tr,S.polynomial;reg_nn=0.,reg_D=0.)
    chosen = map(rules) do (i,j)
        q = S.substitute(p,v[i],r[j])
        @assert isapprox(objective(q),loss[i,j];rtol=1e-10)
        (;i,j,q)
    end
    (;chosen,loss)
end

function forecast(U,M,p,selected)
    ref = S.rollout(U[:,51],p,W.vr_ude).P
    map(selected) do q
        f = S.rollout(U[:,51],q.q,S.polynomial)
        ev = evaluate_forecast(f.P,U[:,TEST_IDX],M[:,TEST_IDX])
        metrics = (ev.log_rmse,ev.e0_mae,ev.a65_mae,sqrt(mean(abs2,f.P-ref)),
                   f.delta,f.rkerr,f.caps)
        @assert all(isfinite,metrics)
        metrics
    end
end

function run()
    mf,mm,uf,um = load_hmd_multi(joinpath(S.root,"data","hmd_21countries_0_99.csv"))
    readrows(name) = split.(readlines(joinpath(S.res,name))[2:end],',')
    fits,paths = readrows("ude_fits.csv"),readrows("ude_paths.csv")
    @assert length(fits)==126 && length(paths)==2520
    results = Vector{Tuple{String,String}}(undef,126)
    Threads.@threads :dynamic for n in eachindex(fits)
        row = fits[n]
        id = join(row[1:4],',')
        c = only(findall(==(row[3]),COUNTRIES))
        U,M = row[2]=="Female" ? (uf,mf) : (um,mm)
        p = S.unpack(row)
        rows = filter(r -> r[1:4]==row[1:4],paths)
        sel = select_pairs(U[:,TRAIN_IDX,c],p,rows)
        scores = forecast(U[:,:,c],M[:,:,c],p,sel.chosen)
        grid,out = IOBuffer(),IOBuffer()
        for i in 1:10,j in 1:10
            println(grid,join((id,i,j,sqrt(sel.loss[i,j])),','))
        end
        for (model,q) in pairs(sel.chosen)
            println(out,join((id,model,q.i,q.j,3+q.i+q.j,sqrt(sel.loss[q.i,q.j]),
                              scores[model]...),','))
        end
        results[n] = (String(take!(grid)),String(take!(out)))
    end
    for (k,name,header) in ((1,"grid","v_terms,r_terms,train_rmse"),
            (2,"scores","model,v_terms,r_terms,n_params,train_rmse,log_rmse,e0_mae,a65_mape,path_rmse,tight_error,rk4_error,cap_count"))
        open(joinpath(S.res,"trajectory_$name.csv"),"w") do io
            println(io,"start,sex,country,seed,",header)
            for row in results
                print(io,row[k])
            end
        end
    end
end
end
if abspath(PROGRAM_FILE)==@__FILE__
    TrajectoryUDE.run()
end
