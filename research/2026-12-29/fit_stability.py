"""Independent check of 51n. Only training outcomes, never verification outcomes.

Rebuild the feature Gram of the original training set. Use a symmetric
eigensolver, invert each 19 x 19 matrix densely, then check against a full
494 x 494 system. Tighten each knot by intersecting cones from *all* other
knots, with no recursive elimination, and invert by direct interpolation.
"""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import logit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flux_audit import A, FIT, H, HOURS, J, KNOTS, Panel, START, TEST, array, check, filehash, save


def cov(panel, meta):
    c = panel.cities
    train = array(panel.path / "input-5568-0.bin", (c, FIT, 3, 49))
    targets = array(panel.path / "thermometer-5568.bin", (c, FIT, 3))
    assert (targets[..., 0] == np.arange(c)[:, None]).all()
    assert (targets[..., 1] == START + np.arange(FIT)).all()
    assert (train[..., :2] == targets[:, :, None, :2]).all() and (train[..., 2] == [1, 2, 3]).all()
    result = np.zeros((26, 26))
    n = 0
    for city in range(c):
        ok = np.isfinite(targets[city, :, 2])
        rows = train[city, ok].reshape(-1, 49)
        assert len(rows) and np.isfinite(rows[:, 21:]).all() and (rows[:, 22] > 0).all()
        n += len(rows)
        scaled = rows[:, 23:] * np.sqrt(A * rows[:, 22:23])
        result += scaled.T @ scaled / (c * len(rows))
    assert n == meta["observations"]
    return (result + result.T) / 2


def matrices(g):
    delta = np.diff(np.eye(J+1), axis=0)[:, 1:-1]
    ridge = 0.001 * J * (delta.T @ delta)
    values, vectors = np.linalg.eigh(g)
    assert values.min() >= -1e-10
    mats = values[:, None, None] * H + ridge
    assert np.linalg.eigvalsh(mats).min() > 0
    inv = np.linalg.inv(mats)
    leverage = np.diagonal(inv, axis1=1, axis2=2)
    whole = np.kron(g, H) + np.kron(np.eye(len(g)), ridge)
    solved = np.linalg.inv(whole)
    selected = np.stack([solved[k::J-1, k::J-1] for k in range(J-1)])
    error = check(selected, np.einsum("ai,ij,bi->jab", vectors, leverage, vectors), 1e-7)
    return vectors, leverage, selected, error, values


def invert(curve, p):
    k = np.sum(curve < p, axis=1)
    assert ((k > 0) & (k <= J)).all()
    idx = np.arange(len(k))
    a, b = curve[idx, k - 1], curve[idx, k]
    return logit(((k - 1) + (p - a) / (b - a)) / J)


def verify(r, out, a, gap, v, lever, selected):
    assert np.isfinite(out).all()
    check(r[:, :3], out[:, :3], 0.)
    x, m, scale = r[:, 23:], r[:, 21], r[:, 22] * A
    radius = np.sqrt(((x @ v)**2 @ lever) * gap / 2)
    idx = np.r_[0, 1, 2, len(x)//2, -1]
    dense = np.einsum("ci,jik,ck->cj", x[idx], selected, x[idx], optimize=True)
    cross = check(np.sqrt(np.maximum(dense, 0.) * gap / 2), radius[idx], 1e-7)
    # The eigenvalue method uses the exact Gram to numerical precision.
    # Rotated row sums can only increase the radius in exact arithmetic.
    assert np.min(out[:, 3:22] - radius) >= -1e-9
    d = check(out[:, 3:22], radius, 1e-7)
    f = np.column_stack((np.zeros(len(x)), np.cumsum(1 + x @ a, axis=1) / J))
    rho = np.pad(radius, ((0, 0), (1, 1)))
    lo, hi = f - rho, f + rho
    lower, upper = np.empty_like(f), np.empty_like(f)
    for j in range(J + 1):
        h = KNOTS[j] - KNOTS
        lower[:, j] = np.max(lo + h - .9 * abs(h), axis=1)
        upper[:, j] = np.min(hi + h + .9 * abs(h), axis=1)
    assert (lower <= f + 1e-9).all() and (upper >= f - 1e-9).all()
    for curve in (lower, f, upper):
        slopes = np.diff(curve, axis=1) * J
        assert slopes.min() >= .1 - 1e-9 and slopes.max() <= 1.9 + 1e-9
    z = np.column_stack([m + scale * invert(t, p) for p in [.1, .5, .9] for t in (upper, f, lower)])
    err_q = check(out[:, 22:31], z, 1e-7)
    err_p = check(out[:, 31:], np.column_stack([t[:, J//2] for t in (lower, f, upper)]), 1e-7)
    for k in (22, 25, 28, 31):
        assert (np.diff(out[:, k:k+3], axis=1) >= -1e-9).all()
    assert (abs(out[:, 25:28]-m[:, None]) <= (scale*np.log(2.8))[:, None]+1e-9).all()
    return d, cross, err_q, err_p


def summarize(out, incoming):
    x = out.reshape(-1, 34)
    lo, pred, hi = x[:, 25:28].T
    c = incoming[..., 21].reshape(-1)
    sd = incoming[..., 22].reshape(-1)
    # Strict inequalities. At equality the decision is unresolved.
    up = lo > c
    down = hi < c
    assert not np.any(up & down)
    width = hi - lo
    assert np.isfinite(width).all() and (width >= 0.).all()
    return dict(n=len(c), up=int(up.sum()), down=int(down.sum()), direction=float(np.mean(up | down)),
                width_median=float(np.median(width)), width_p95=float(np.quantile(width, .95)),
                width_max=float(width.max()), width_to_structural_median=float(np.median(width / (2*sd*A*np.log(2.8)))),
                abs_move_median=float(np.median(abs(pred-c))), unresolved=int((~(up|down)).sum()))


def run(mode):
    panel = Panel(mode)
    root = panel.path
    meta = json.loads((root / "fit.json").read_text())["full"]
    a = panel.profile("full", meta["observations"])
    v, lever, selected, d, eigen = matrices(cov(panel, meta))
    gap = meta["gap"]
    assert np.isfinite(gap) and gap >= 0.
    errors = []
    reports = []
    same = []
    files = ["input-5568-0.bin", "thermometer-5568.bin", "fit.json", "full.flux"]
    for extra in (0, 1):
        files.extend([f"forecast{extra}.bin", f"input-8760-{extra}.bin", f"fit-band{extra}.bin"])
        x = array(root / f"input-8760-{extra}.bin", (panel.cities, HOURS, 3, 49))[:, TEST:]
        z = array(root / f"fit-band{extra}.bin", (panel.cities, HOURS-TEST, 3, 34))
        assert (z[..., 0] == np.arange(panel.cities)[:, None, None]).all()
        assert (z[..., 1] == START + np.arange(TEST, HOURS)[None, :, None]).all()
        assert (z[..., 2] == [1, 2, 3]).all()
        for city in range(panel.cities):
            errors.append(verify(x[city].reshape(-1, 49), z[city].reshape(-1, 34), a, gap, v, lever, selected))
        same.append(z[panel.lags == 24])
        reports.append(dict(extra=extra, all=summarize(z, x), leads=[
            summarize(z[:, :, k], x[:, :, k]) for k in range(3)
        ]))
    check(same[0], same[1], 0.)
    worst = np.max(errors, axis=0)
    result = dict(mode=mode, gap=gap, lowest=float(eigen.min()), highest=float(eigen.max()),
                  full_system_error=d, max_errors=dict(zip(["radius", "full_system_radius", "quantiles", "cdf"], worst.tolist())),
                  hashes={n: filehash(root/n) for n in files}, cases=reports)
    save(root / "fit-band.json", result)
    print(mode, reports[0]["all"], reports[1]["all"], "errors", worst, "dense", d)


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in (["simulated"], ["separated"])
    run(sys.argv[1])
