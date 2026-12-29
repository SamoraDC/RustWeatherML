"""Independent thermometer and calendar minimization, Amendment 50.

Derive each sensitivity from the underlying forecast arrays, not the Rust scores.
The dual is evaluated at all observed values, without sorting weeks or moving mass.
"""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import OUT,TIMES,arms,array,sha
from native_tables import panel
from schedule_review import R48,immutable_json

TOL=1.e-10

def check_dro(g,report):
    np.testing.assert_allclose(g,report["weekly"],atol=TOL,rtol=0.)
    assert abs(g.mean()-report["average"])<TOL
    w=len(g)
    lower=np.minimum(g[None,:],g[:,None]).mean(1)
    slope=g-g.min()
    nonzero=slope>0.
    if g.mean()<=0.:
        critical=0.
    elif g.min()>0.:
        critical=None
    else:
        critical=max(0.,float(np.max(lower[nonzero]/slope[nonzero])))
    actual=report["break_even"]
    if min(abs(g.mean()),abs(g.min()))>TOL:
        if critical is None:assert actual is None
        else:assert actual is not None and abs(critical-actual)<TOL,(critical,actual)
    else:
        assert report["unresolved"]
    maximum=0.
    assert len(report["results"])==6
    for witness,r in zip(report["results"],[0.,1/w,2/w,.1,.25,1.]):
        q=np.array(witness["weights"])
        assert q.shape==g.shape and (q>=0.).all() and abs(q.sum()-1.)<TOL
        variation=np.linalg.norm(q-1/w,1)/2
        assert abs(r-witness["radius"])<TOL and variation<=r+TOL
        assert abs(variation-witness["moved"])<TOL
        dual=(lower-r*slope).max()
        loss=q@g
        maximum=max(maximum,abs(dual-loss),abs(dual-witness["score"]),abs(loss-witness["lower_bound"]))
    assert maximum<TOL,maximum
    return dict(achievement=maximum,critical=critical,positive_weeks=int(np.sum(g>0.)))

def compare(y,a,b,report,precision="f4"):
    # Left and right endpoints and all distinct kinks of the paired sum, shared by leads.
    assert a.shape==b.shape and a.shape[:2]==y.shape
    n=len(y)
    w=y.shape[1]//168
    k=w*168
    assert n==14 and w in (18,52)
    y=y[:,:k,None].astype(float)
    a,b=[z[:,:k].astype(precision).astype(float) for z in (a,b)]
    ok=np.isfinite(y)&np.isfinite(a)
    missing=(ok&~np.isfinite(b)).sum()
    assert missing==report["fallback"]
    assert report["scheduled"]==n*3*k and report["ignored_tail"]==n*3*(a.shape[1]+(24 if w==52 else 0)-k)
    count=ok.sum((1,2))
    np.testing.assert_array_equal(count,report["eligible"])
    assert (count>0).all()
    x=np.where(ok,a-y,0.)
    z=np.where(ok&np.isfinite(b),b-y,x)
    measured=(abs(x)-abs(z)).sum(-1)
    lo=measured.copy()
    for h in [-.5,.5]+[np.clip(v[:,:,j:j+1],-.5,.5) for v in (x,z) for j in range(3)]:
        lo=np.minimum(lo,(abs(x-h)-abs(z-h)).sum(-1))
    # Evaluate the integral via the antiderivative u |u| / 2.
    def uniform_loss(v):
        return ((v+.5)*abs(v+.5)-(v-.5)*abs(v-.5))*.5
    uniform=(uniform_loss(x)-uniform_loss(z)).sum(-1)
    assert (lo<=measured+TOL).all() and (lo<=uniform+TOL).all()
    out={}
    for tag,values in (("reported",measured),("lower",lo),("rounding",uniform)):
        weeks=(values.reshape(n,w,168).sum(2)/count[:,None]).mean(0)*w
        out[tag]=dict(eligible=count.sum(),fallback=missing,average=weeks.mean(),
                      **check_dro(weeks,report[tag]))
    return out

def validate(mode):
    if mode=="legacy":
        root=OUT
        old=arms()
        x,y,a={"v3":old["v3"]},array("obs")[:,:,0],old["J1"]
    elif mode=="both":
        root=R48
        _,old,y=panel()
        _,new,label=panel(R48)
        np.testing.assert_array_equal(y,label)
        x,a={"published":old["published"]},new["published"]
    elif mode in ("native","separated"):
        root=OUT if mode=="native" else R48
        _,new,y=panel(root)
        x,a={k:new[k] for k in ("v3","J1")},new["published"]
    else:
        raise ValueError(mode)
    path=root/f"calendar-{mode}.json"
    raw=json.loads(path.read_text())
    assert set(raw)==set(x)
    checks={k:compare(y,v,a,raw[k]) for k,v in x.items()}
    immutable_json(root/f"calendar-{mode}-audit.json",dict(checks=checks,sha=sha(path)))
    print(mode,checks)
if __name__=="__main__":validate(sys.argv[1])
