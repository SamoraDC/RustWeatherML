"""51t. Independent check using cell means of clipped logistic quantiles.

Unlike Rust, do not integrate piecewise linear hats or keep running heaps.
Prices of a correction are recovered by clamping a logistic random variable
to the interval between the original and changed targets. The adjacent
differences of its 20 conditional means equal the 19 integrated hats by
parts. Additive constants are immaterial. Sort all group contributions.
Only the 232 pre-evaluation days carry training labels.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import xlogy, expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_stability import cov, invert, matrices
from flux_audit import A, FIT, HOURS, J, KNOTS, Panel, START, TEST, array, check, filehash, save


def rel(x, y):
    x, y = np.broadcast_arrays(x, y)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    tol = np.max(abs(x-y)/(1+abs(y)), initial=0.)
    assert tol <= 1e-8, tol
    return float(tol)


def sorted_costs(panel, groups):
    data = array(panel.path/"input-5568-0.bin", (panel.cities, FIT, 3, 49))
    truth = array(panel.path/"thermometer-5568.bin", (panel.cities, FIT, 3))
    assert (truth[...,0] == np.arange(panel.cities)[:,None]).all()
    assert (truth[...,1] == START + np.arange(FIT)).all()
    assert (data[...,:2] == truth[:,:,None,:2]).all() and (data[...,2] == [1,2,3]).all()
    v = KNOTS
    ent = xlogy(v, v) + xlogy(1-v,1-v)
    unbounded = J*np.diff(ent)
    values = []
    counts = []
    for city in range(panel.cities):
        ok = np.isfinite(truth[city,:,2])
        y = truth[city,ok,2]
        counts.append(len(y))
        rows = data[city,ok]
        x, m, a = rows[...,23:], rows[...,21], rows[...,22]*A
        assert len(y) and np.isfinite(rows[...,21:]).all() and (a>0).all()
        z = (y[:,None] - m) / a
        def above(t):
            # Integral of the positive part of logit(u)-t from zero to v
            t = t[...,None]
            e = np.where(v>expit(t), ent - t*v + np.logaddexp(0,t), 0.)
            return J*np.diff(e, axis=-1)
        right = above(z)
        def charge(d):
            assert np.diff(d,axis=-1).min() > -1e-10
            avg = np.mean(abs(d-np.median(d,axis=-1,keepdims=True)),axis=-1)
            costs = np.stack((np.std(d,axis=-1)*np.linalg.norm(x,axis=-1)/np.sqrt(.001),
                              1.8*avg*np.max(abs(x),axis=-1)), axis=-1)
            return (costs*a[...,None]).mean(axis=1) / (panel.cities * len(y))
        terms = [np.maximum(charge(above(z-0.5/a)-right), charge(right-above(z+0.5/a))),
                 np.maximum(charge(unbounded-right), charge(right))]
        values.append(np.stack(terms,axis=1))
    assert sum(counts) == groups
    flat = np.concatenate(values,axis=0)
    assert flat.shape == (groups,2,2) and np.all(flat[:,0,:] <= flat[:,1,:]+1e-10)
    return np.sort(flat,axis=0)[::-1].cumsum(axis=0)


def budgets(panel, meta, receipt):
    assert receipt["groups"]*3 == meta["observations"]
    assert receipt["pairs"] == 2*panel.cities*3*(HOURS-TEST)
    assert len(receipt["plans"]) == 4
    ordered = sorted_costs(panel, receipt["groups"])
    maximum = max(rel(receipt["gap"], meta["gap"]),rel(receipt["weight"],3*panel.cities))
    cases = []
    for i, r in enumerate(receipt["plans"]):
        assert r["reports"] == [1,24][i%2] and r["limit"] == [.5,None][i//2]
        k = min(r["reports"], receipt["groups"])
        slope, cap = ordered[k-1,i//2]
        gap = meta["gap"]
        # Find the positive root of q - slope * sqrt(q) - gap/2.
        rmax = max(np.roots([1.,-slope,-gap/2]))
        q = min(rmax**2, gap/2+cap)
        maximum = max(maximum, rel([r["slope"],r["ceiling"],r["energy"]],[slope,cap,q]))
        cases.append(dict(stress="capped" if i<2 else "free", reports=k,
                          energy=float(q), slope=float(slope), ceiling=float(cap)))
    return cases, maximum


def stress(rows, z, profile, plans, vectors, leverage):
    x, m, a = rows[:,23:], rows[:,21], rows[:,22]*A
    check(rows[:,:3],z[:,:3],0.)
    f = np.column_stack((np.zeros(len(x)),np.cumsum(1+x@profile,axis=1)/J))
    err = rel(z[:,3],m+a*invert(f,.5))
    factor = (x@vectors)**2 @ leverage
    for j, spec in enumerate(plans):
        radius = np.pad(np.sqrt(factor*spec["energy"]),((0,0),(1,1)))
        lo, hi = np.empty_like(f), np.empty_like(f)
        for k in range(J+1):
            h = KNOTS[k]-KNOTS
            lo[:,k] = np.max(f-radius+h-.9*abs(h),axis=1)
            hi[:,k] = np.min(f+radius+h+.9*abs(h),axis=1)
        ml, mh = m+a*invert(hi,.5), m+a*invert(lo,.5)
        q = z[:,4+j*3:7+j*3]
        assert np.all(q[:,0] <= z[:,3]) and np.all(z[:,3] <= q[:,1])
        err = max(err, rel(q[:,:2],np.column_stack((ml,mh))))
        check(q[:,2], (ml>m).astype(float)-(mh<m).astype(float),0.)
    return err


def summary(three):
    lo,hi,sign = three.reshape(-1,3).T
    width = hi-lo
    return dict(n=len(lo), direction=float(np.mean(sign!=0)), up=int(sum(sign>0)),down=int(sum(sign<0)),
                unresolved=int(sum(sign==0)), width_median=float(np.median(width)),
                width_p95=float(np.quantile(width,.95)),width_max=float(np.max(width)))


def main(mode):
    panel = Panel(mode)
    root = panel.path
    meta = json.loads((root/"fit.json").read_text())["full"]
    original = json.loads((root/"fit-band.json").read_text())
    receipt = json.loads((root/"label-impact.json").read_text())
    plans, error = budgets(panel,meta,receipt)
    profile = panel.profile("full",meta["observations"])
    vectors, leverage, _, _, _ = matrices(cov(panel,meta))
    cases = []
    same = []
    files = ["input-5568-0.bin","thermometer-5568.bin","fit.json","fit-band.json","full.flux","label-impact.json"]
    for extra in (0,1):
        files.extend([f"forecast{extra}.bin",f"input-8760-{extra}.bin",f"fit-band{extra}.bin",f"label-band{extra}.bin"])
        x = array(root/f"input-8760-{extra}.bin",(panel.cities,HOURS,3,49))[:,TEST:]
        z = array(root/f"label-band{extra}.bin",(panel.cities,HOURS-TEST,3,16))
        fit = array(root/f"fit-band{extra}.bin",(panel.cities,HOURS-TEST,3,34))
        assert np.isfinite(z).all() and (z[...,3] == fit[...,26]).all()
        for city in range(panel.cities):
            error = max(error,stress(x[city].reshape(-1,49), z[city].reshape(-1,16),profile,plans,vectors,leverage))
        same.append(z[panel.lags==24])
        arm = []
        for j, plan in enumerate(plans):
            v = z[...,4+3*j:7+3*j]
            assert (v[...,0] <= fit[...,25]+1e-9).all() and (v[...,1] >= fit[...,27]-1e-9).all()
            arm.append(dict(all=summary(v),leads=[summary(v[:,:,k]) for k in range(3)], **plan))
        cases.append(dict(extra=extra, base=original["cases"][extra], stress=arm))
        print(mode,extra,[round(p["all"]["direction"],5) for p in arm])
    check(same[0],same[1],0.)
    result = dict(mode=mode, gap=meta["gap"], groups=receipt["groups"], n=receipt["pairs"], cases=cases,
                  max_normalized_error=error, hashes={n:filehash(root/n) for n in files})
    save(root/"label-check.json",result)
    print("max normalized absolute difference",error)


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in (["simulated"],["separated"])
    main(sys.argv[1])
