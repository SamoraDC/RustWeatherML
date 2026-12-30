"""Recalculate population regrets of a fully synthetic diffusion in rank.
No access to the weather data, actual model weights, or training labels.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flux_audit import H, J, KNOTS, UNIT, WEIGHT, check, filehash, save

def cdf(y,z):
    u = expit(y)
    return u + z*np.minimum(u,1-u)

def integrate(a,b,z):
    y = a[:,None] + (b-a)[:,None]*UNIT
    return ((2*cdf(y,z[:,None])-1) @ WEIGHT) * (b-a)

def hinge(a,z):
    # CDF kink is at physical zero. Integrate from zero to either endpoint.
    return integrate(np.zeros_like(z),a,z)

def score(part):
    assert len(part) == 1028
    z = part[:,4]
    b = part[:,12:]
    assert np.all(b[:,0]==0) and np.all(b[:,-1]==1)
    ratio = J*np.diff(b,axis=1)
    assert np.min(ratio)>=0.1-1e-12 and np.max(ratio)<=1.9+1e-12
    true = KNOTS + z[:,None]*np.minimum(KNOTS,1-KNOTS)
    def crps(dist):
        err = (dist - true)[:,1:-1]
        return np.einsum('ij,ij->i', err@H,err)
    excess, base = crps(b), crps(KNOTS)
    probs = [.5,.1,.9,.025,.975]
    median,lo80,hi80,lo95,hi95 = logit(np.array([np.interp(probs,row,KNOTS) for row in b])).T
    oracle = logit(np.array([np.interp(.5,row,KNOTS) for row in true]))
    abs_base = -hinge(oracle,z)
    abs_excess = hinge(median,z)+abs_base
    cov80 = cdf(hi80,z)-cdf(lo80,z)
    cov95 = cdf(hi95,z)-cdf(lo95,z)
    checks = [median,base,excess,abs_base,abs_excess,cov80,cov95]
    err = check(part[:,5:12],np.stack(checks,axis=1),1e-9)
    assert min(np.min(excess),np.min(abs_excess))>=-1e-12
    def report(s):
        out = {}
        for key,x in zip("median base_crps crps base_mae mae p80 p95".split(),checks):
            out[key] = float(x[s].mean())
        for k,x in (("80",cov80),("95",cov95)):
            out["mean_abs_error_"+k] = float(abs(x[s]-int(k)/100).mean())
        for k in ("mae","crps"):
            out["removed_"+k] = (1.-out[k]/out["base_"+k] if out["base_"+k]>0 else None)
        return out
    return dict(error=err,min_density=float(np.min(ratio)),max_density=float(np.max(ratio)),
                independent=report(slice(0,1024)),corners=[report([j]) for j in range(1024,1028)])

def main(where):
    path = where/"known.csv"
    expected = "n,fitted,scenario,index,z,median,base_crps,crps,base_mae,mae,p80,p95" + "".join(",b"+str(j) for j in range(J+1))
    with path.open() as f:
        assert f.readline().strip()==expected
    a = np.loadtxt(path,delimiter=",",skiprows=1)
    assert a.shape==(9252,33) and np.isfinite(a).all()
    report = dict(sha256=filehash(path),rows=len(a),by_n={})
    for n in (1024,8192,65536):
        arms = report["by_n"][str(n)] = {}
        for arm,fit,z in [("null",0,0),("signal",.6,.6),("reversal",.6,-.6)]:
            sel = a[(a[:,0]==n)&(a[:,1]==fit)&(a[:,2]==z)]
            assert np.array_equal(sel[:,3],np.arange(1028))
            assert np.array_equal(sel[:,4],z*(1-2*(np.arange(1028)%2)))
            if arm=="signal":
                signal_forecast = sel[:,[5,*range(12,33)]]
            if arm=="reversal":
                assert np.array_equal(signal_forecast,sel[:,[5,*range(12,33)]])
            arms[arm] = score(sel)
            t=arms[arm]["independent"]
            print(n,arm,"CRPS MAE coverage80 coverage95",*[round(t[k],8) for k in ("crps","mae","p80","p95")])
    null,signal,rev = [report["by_n"]["65536"][k]["independent"] for k in ("null","signal","reversal")]
    report["checks"] = dict(signal_crps=signal["removed_crps"]>=.90,
        signal_mae=signal["removed_mae"]>=.90,null_crps=null["crps"]<.001,
        null_p80=null["mean_abs_error_80"]<.03,reversal_crps=rev["crps"]>rev["base_crps"],
        reversal_mae=rev["mae"]>rev["base_mae"])
    report["max_difference"] = max(a["error"] for b in report["by_n"].values() for a in b.values())
    report["pass"] = all(report["checks"].values())
    print(report["checks"],report["max_difference"])
    save(where/"known.json",report)

if __name__=="__main__":
    assert __debug__, "checks require Python assertions"
    main(Path(sys.argv[1]) if len(sys.argv)==2 else Path("data/cache/r35/h51-demo"))
