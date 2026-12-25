"""Fixed-coefficient spatial sensitivity on the published constant-model fits."""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def simulate(U, params, refinement, centred, steps):
    dx = 1/refinement
    x = np.arange(99*refinement+1)*dx
    u = np.array([np.interp(x, np.arange(100), row) for row in U[:, 0]])
    v, D, r, length, drift = params.T[:, :, None]
    a = v/(1+np.exp((30-x)/6))
    b = D/(1+np.exp((5-x)/2))
    sink = r*np.exp(-x/length) + drift
    # Exactly equivalent centred representation of the backward difference.
    diffusion = b + (0 if centred else a*dx/2)
    assert np.max(2*diffusion/dx**2)/steps <= 1

    def rhs(y):
        grad = np.diff(y, axis=1)/dx
        z = -sink.copy()
        z[:, 0] -= a[:, 0]*grad[:, 0]
        z[:, -1] -= a[:, -1]*grad[:, -1]
        z[:, 1:-1] -= a[:, 1:-1]*(grad[:, :-1]+grad[:, 1:])/2
        z[:, 1:-1] += diffusion[:, 1:-1]*np.diff(grad, axis=1)/dx
        return z

    path = []
    for _ in range(16):
        for _ in range(steps):
            k1 = rhs(u)/steps
            k2 = rhs(u+k1/2)/steps
            k3 = rhs(u+k2/2)/steps
            k4 = rhs(u+k3)/steps
            u += (k1+2*k2+2*k3+k4)/6
        path.append(u[:, ::refinement].copy())
    out = np.stack(path, axis=1)
    assert np.isfinite(out).all()
    return out


def main():
    with (RES/"country_wave_multipliers.csv").open() as f:
        rows = list(csv.DictReader(f))
    ids = {(r["country"],r["sex"]):i for i,r in enumerate(rows)}
    assert len(ids) == len(rows) == 42
    U = np.full((42,17,100),np.nan)
    with (ROOT/"data/hmd_21countries_0_99.csv").open() as f:
        for r in csv.DictReader(f):
            t = int(r["year"])-2000
            if t >= 0:
                U[ids[r["country"],r["sex"]], t, int(r["age"])] = float(r["u_log"])
    assert np.isfinite(U).all()
    fields = ("v0_const","D_const","r0_const","Lr_const","r_inf_const")
    params = np.array([[float(r[k]) for k in fields] for r in rows])
    with (RES/"per_pop_metrics.csv").open() as f:
        expected = {(r["country"],r["sex"]):float(r["log_rmse"])
                    for r in csv.DictReader(f) if r["model"]=="Wave-PDE-Const"}
    target = U[:,1:]
    rough = lambda y: np.mean(np.diff(y[:,:,40:],n=2,axis=2)**2,axis=(1,2))
    with (RES/"spatial_check.csv").open("w") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["scheme","dx","median_log_rmse","median_rough_ratio","step_halving_max","max_vs_original"])
        for centred in (False, True):
            for n in (1,2,4):
                steps = 16*n*n
                out = simulate(U,params,n,centred,steps)
                fine = simulate(U,params,n,centred,2*steps)
                err = np.max(abs(out-fine))
                assert err < 1e-4, err
                scores = np.sqrt(np.mean((fine-target)**2,axis=(1,2)))
                delta = max(abs(scores[i]-expected[key]) for key,i in ids.items())
                if n == 1 and not centred:
                    assert delta < 1e-5, delta
                w.writerow(["centred" if centred else "upwind",1/n,np.median(scores),
                            np.median(rough(fine)/rough(target)),err,delta])


if __name__ == "__main__":
    main()
