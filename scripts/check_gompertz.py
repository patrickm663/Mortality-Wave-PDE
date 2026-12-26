"""Roll out symbolic fields with local or fixed adult Gompertz slopes."""
import ast
import csv
import operator
import numpy as np
from summarise_fields import ROOT, read, save

AGE = np.arange(100)
Z = (AGE - 50) / 50
ADULT = 1 / (1 + np.exp(-(AGE - 30)/6))
DIFF = 1 / (1 + np.exp(-(AGE - 5)/2))
BLEND = np.clip((AGE - 40)/10, 0, 1)
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


def expression(node, z, s):
    """Evaluate only the four operators and two variables of the search."""
    if isinstance(node, ast.Name):
        return {"z": z, "s": s}[node.id]
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -expression(node.operand, z, s)
    if isinstance(node, ast.BinOp):
        return OPS[type(node.op)](expression(node.left, z, s), expression(node.right, z, s))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "tanh" and len(node.args) == 1 and not node.keywords):
        return np.tanh(expression(node.args[0], z, s))
    raise ValueError(ast.dump(node))


def key(r):
    return int(r["start"]), r["sex"], r["country"]


def slope(u):
    x = AGE[40:90] - 64.5
    return (u[..., 40:90] * x).sum(-1, keepdims=True) / (x*x).sum()


def integrate(u0, v, r, d, fixed, n):
    # Half-step field samples support both resolutions without interpolation.
    u = u0.copy()
    b = slope(u0)
    mix = BLEND if fixed else 0
    h = 1/n
    out = []

    def rhs(y, i):
        grad = np.diff(y, axis=-1)
        lap = np.zeros_like(y)
        lap[:, 1:-1] = np.diff(grad, axis=-1)
        local = np.concatenate((grad[:, :1], grad), axis=-1)
        return -ADULT*v[:, i]*(local + mix*(b-local)) + DIFF*d*lap - r[:, i]

    for j in range(16*n):
        k1 = rhs(u, 2*j)
        k2 = rhs(u+h*k1/2, 2*j+1)
        k3 = rhs(u+h*k2/2, 2*j+1)
        k4 = rhs(u+h*k3, 2*j+2)
        u += h/6*(k1+2*k2+2*k3+k4)
        if (j+1) % n == 0:
            out.append(u.copy())
    return np.stack(out, axis=1)


def life(u):
    logm = np.maximum(u, np.log(1e-8))
    x = np.arange(-7, 8)
    b = np.clip((logm[..., -15:]*x).sum(-1, keepdims=True)/(x*x).sum(), .04, .16)
    tail = np.minimum(np.exp(logm[..., -1:]+b*np.arange(1, 12)), 2.5)
    m = np.concatenate((np.exp(logm), tail), axis=-1)
    p = np.exp(-m)
    p[..., 0] = 1-m[..., 0]/(1+.9*m[..., 0])
    l = np.cumprod(p[..., :110], axis=-1)
    e = .1 + .9*l[..., 0] + .5*(l[..., :-1]+l[..., 1:]).sum(-1)
    a = (np.cumprod(p[..., 65:110], axis=-1)/1.03**np.arange(1, 46)).sum(-1)
    return e, a


def network(row, s):
    w = np.array([float(row[f"w{i}"]) for i in range(1, 21)])
    def neural(k):
        return sum(w[12+4*k+i]*np.tanh(w[2*i]*Z + w[2*i+1]*s + w[8+i]) for i in range(4))

    return neural(0), neural(1)


def symbolic(row, equations, s):
    values = []
    for field in "vr":
        eq = equations[key(row), field]
        node = ast.parse(eq["equation"], mode="eval").body
        values.append(np.broadcast_to(expression(node, Z, s), (len(s), 100)))
    return values


def fields(row, equations, family):
    future = np.tanh((20+np.arange(513)[:, None]/32)/18)
    if family == "Neural":
        corrections = network(row, future)
    else:
        train = np.tanh((np.arange(201)[:, None]/4-30)/18)
        for k, (y, fit) in enumerate(zip(network(row, train), symbolic(row, equations, train))):
            r2 = 1-np.mean((fit-y)**2)/np.var(y)
            assert abs(r2-float(equations[key(row), "vr"[k]]["r2"])) < 1e-8
        corrections = symbolic(row, equations, future)
    dv, dr = corrections
    v = np.minimum(np.logaddexp(0, float(row["v0"])+dv), 1.)
    length = 2 + 28/(1+np.exp(-float(row["Lr_raw"])))
    r = np.logaddexp(0, float(row["r0"]))*np.exp(-AGE/length)+float(row["r_inf"])+.04*dr
    return v, r


def score(fits, data, equations, family):
    curves = np.stack([data[key(row)[1:]] for row in fits])
    anchor, obs = curves[:, 0], curves[:, 1:]
    e0, a0 = life(obs)
    d = .5/(1+np.exp(-np.array([float(r["D_raw"]) for r in fits])[:, None]))
    v, r = map(np.stack, zip(*(fields(row, equations, family) for row in fits)))
    for fixed in (False, True):
        pred = integrate(anchor, v, r, d, fixed, 16)
        coarse = integrate(anchor, v[:, ::2], r[:, ::2], d, fixed, 8)
        delta = np.max(abs(coarse-pred), axis=(1, 2))
        assert np.isfinite(pred).all() and delta.max() < 1e-4, (fixed,delta.max(),np.isnan(anchor).sum())
        e, a = life(pred)
        for i, row in enumerate(fits):
            start, sex, country = key(row)
            err = pred[i]-obs[i]
            yield dict(start=start, sex=sex, country=country,
                       model=family+("Gompertz" if fixed else ""), slope=slope(anchor)[i, 0],
                       log_rmse=np.sqrt(np.mean(err**2)), adult_rmse=np.sqrt(np.mean(err[:, 40:]**2)),
                       e0_mae=np.mean(abs(e[i]-e0[i])), a65_mape=100*np.mean(abs(a[i]/a0[i]-1)),
                       inversions=np.sum(np.diff(pred[i, :, 40:]) < 0), rk4_error=delta[i])


def check_affine():
    # With a constant effective speed an affine log schedule translates exactly.
    initial = (-9 + .095*AGE)[None, :]
    v = np.broadcast_to(.2/ADULT, (1, 65, 100))
    expected = initial - .095*.2*np.arange(1, 17)[:, None]
    for fixed in (True, False):
        path = integrate(initial, v, np.zeros_like(v), .1, fixed, 2)
        np.testing.assert_allclose(path[0], expected, rtol=0, atol=1e-11)


def run(families=("Neural", "SR")):
    check_affine()
    data = {}
    with (ROOT/"data/hmd_21countries_0_99.csv").open() as f:
        for row in csv.DictReader(f):
            t = int(row["year"])-2000
            if t >= 0:
                k = row["sex"], row["country"]
                if k not in data:
                    data[k] = np.full((17, 100), np.nan)
                data[k][t, int(row["age"])] = float(row["u_log"])
    fits = read("ude_fits")
    assert len(data) == 42 and len(set(map(key, fits))) == len(fits) == 126
    eq = {(key(r), r["field"]): r for r in read("sr_equations")} if "SR" in families else {}
    scores = [r for family in families for i in range(0, 126, 14)
              for r in score(fits[i:i+14], data, eq, family)]
    original = {(key(r), r["model"]): r for r in read("ude_scores")}
    for r in scores:
        if r["model"] == "Neural":
            for metric in ("log_rmse", "e0_mae", "a65_mape"):
                assert abs(r[metric]-float(original[key(r), "Neural"][metric])) < 1e-5
    if "SR" in families:
        save("gompertz_scores", scores)
        summarise(scores, original)
    return scores


def summarise(scores, original):
    rng = np.random.default_rng(42601)
    idx = rng.integers(0, 21, (20000, 21))
    rows = []
    for start in (1, 2, 3):
        groups = {}
        for row in scores:
            if row["start"] == start:
                groups.setdefault(row["model"], []).append(row)
        groups["Cubic"] = [original[key(r), "Both"] for r in groups["Neural"]]

        def values(model, field):
            ordered = sorted(groups[model], key=lambda r: (r["country"], r["sex"]))
            assert len(ordered) == 42 and all(
                ordered[i]["country"] == ordered[i+1]["country"] and
                ordered[i]["sex"] != ordered[i+1]["sex"] for i in range(0, 42, 2))
            return np.array([float(r[field]) for r in ordered])

        for model, base in (("SR", "Cubic"), ("SR", "Neural"), ("SRGompertz", "SR"),
                            ("NeuralGompertz", "Neural"), ("SRGompertz", "Neural")):
            err = values(model, "log_rmse")
            ref = values(base, "log_rmse")
            diff = err-ref
            boot = np.median(diff.reshape(21, 2)[idx].reshape(-1, 42), axis=1)
            lo, hi = np.quantile(boot, [.025, .975])
            rows.append(dict(start=start, model=model, reference=base,
                             log_rmse=np.median(err), ref_rmse=np.median(ref),
                             median_delta=np.median(diff), lo=lo, hi=hi, wins=sum(diff<0),
                             adult_rmse=np.median(values(model, "adult_rmse")),
                             e0_mae=values(model, "e0_mae").mean(),
                             a65_mape=values(model, "a65_mape").mean(),
                             inversions=sum(values(model, "inversions"))))
    save("gompertz_summary", rows)


if __name__ == "__main__":
    run()
