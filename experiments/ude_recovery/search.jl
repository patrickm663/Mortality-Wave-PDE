# Run from the repository root with julia --project=experiments/ude_recovery experiments/ude_recovery/search.jl
module UDERecovery
import SymbolicRegression as SR
const results = joinpath(@__DIR__, "..", "..", "results")

function design(ages, years)
    reduce(hcat, [[(x-50)/50, tanh((t-30)/18)] for t in years for x in ages])
end

# Same two pre-link outputs as MortalityWavePDE.mlp2_2. The search environment
# needs only the saved weights, never the mortality observations.
function targets(X, w, k)
    [sum(w[12+4*(k-1)+i] * tanh(w[2i-1]*z + w[2i]*s + w[8+i])
         for i in 1:4) for (z,s) in eachcol(X)]
end

function search(X, grid, w, k, seed)
    options = SR.Options(binary_operators=[+, -, *], unary_operators=[tanh],
        maxsize=15, populations=2, population_size=32, ncycles_per_iteration=60,
        seed=seed, deterministic=true, progress=false, verbosity=0, save_to_file=false)
    hall = SR.equation_search(X, targets(X,w,k); niterations=8,
        options=options, parallelism=:serial)
    y = targets(grid,w,k)
    ss = sum(abs2, y .- sum(y)/length(y))
    candidates = map(SR.calculate_pareto_frontier(hall)) do member
        tree = member.tree
        pred, ok = SR.eval_tree_array(tree,grid,options)
        @assert ok && all(isfinite,pred)
        r2 = 1 - sum(abs2, pred .- y)/ss
        (nodes=SR.compute_complexity(tree,options), r2=r2,
         equation=SR.string_tree(tree,options; variable_names=["z","s"]))
    end
    cutoff = maximum(c.r2 for c in candidates)-0.01
    argmin(c -> c.nodes, filter(c -> c.r2 >= cutoff, candidates))
end

function run(; limit=126, path=joinpath(results,"sr_equations.csv"))
    X = design([0:4:96;99], 0:2:50)
    grid = design(0:99,0:0.25:50)
    rows = readlines(joinpath(results,"ude_fits.csv"))[2:end]
    @assert length(rows)==126
    open(path*".tmp","w") do io
        println(io,"start,sex,country,field,search_seed,nodes,r2,equation")
        for (i,line) in enumerate(rows[1:limit])
            row = split(line,',')
            weights = parse.(Float64,row[11:end])
            for k in 1:2
                seed = 31000+2i+k
                c = search(X,grid,weights,k,seed)
                println(io,join((row[1:3]...,("v","r")[k],seed,c.nodes,c.r2,c.equation),','))
            end
            flush(io)
        end
    end
    mv(path*".tmp",path;force=true)
    nothing
end
end
if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) ? UDERecovery.run() : UDERecovery.run(path=only(ARGS))
end
