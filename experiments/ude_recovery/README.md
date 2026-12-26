# Recovering the neural terms of the mortality UDE

This Part II experiment starts from the 126 population fits in
[ude_fits.csv](../../results/ude_fits.csv). The Julia search reads only the
saved network weights. The separate Python evaluation needs NumPy and the
local HMD data in `data/hmd_21countries_0_99.csv`. If the data are absent,
run `python3 scripts/fetch_hmd_multi.py` first.

Run these commands from the repository root. The isolated Julia environment
keeps the search dependencies separate from the forecasting project.

```sh
mkdir -p logs
julia --project=experiments/ude_recovery -e 'using Pkg; open(io -> Pkg.instantiate(; io=io), "logs/pkg.log", "w")' > logs/instantiate.log 2>&1
julia --project=experiments/ude_recovery experiments/ude_recovery/search.jl > logs/search.log 2>&1
python3 scripts/recover_ude.py > logs/recover.log 2>&1
```

The search writes [the two equations per fit](../../results/sr_equations.csv).
Here `z` is (age − 50)/50 and `s` is tanh((year − 1980)/18). The equations
replace the neural outputs before the velocity link and reaction scaling.
The evaluator compares these outputs with the fitted network and integrates
the UDE with each correction replaced separately and both together.
The [individual scores](../../results/ude_recovery.csv) and
[medians](../../results/ude_recovery_summary.csv) use the original neural
paths as references. The cubic comparison reads the archived results in
`ude_paths.csv` and `ude_scores.csv`.

The separate `scripts/check_gompertz.py` sensitivity experiment changes the
adult transport slope. Its results are excluded from the recovery analysis.
