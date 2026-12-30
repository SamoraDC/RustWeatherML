"""Independent slope sweep on arrays behind the fixed-point panels, amendment 51q."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import OUT,CITIES,array,arms,sha
from native_tables import panel
from schedule_review import R48,immutable_json

TOL=1e-9

def source(mode):
    if mode=="legacy":
        old=arms()
        return OUT,array("obs")[:,:,0],{"v3":old["v3"]},old["J1"]
    if mode=="both":
        _,old,y=panel()
        _,new,z=panel(R48)
        np.testing.assert_array_equal(y,z)
        return R48,y,{"published":old["published"]},new["published"]
    if mode in ("native","separated"):
        root=OUT if mode=="native" else R48
        _,new,y=panel(root)
        return root,y,{k:new[k] for k in ("v3","J1")},new["published"]
    if mode=="flux":
        from flux_review import Panel,load,BASE
        o=Panel("separated")
        y,pt,_,_,_=load(o,0)
        return o.path,y[...,0],{name:pt[name] for name in BASE},pt["full"]
    raise ValueError(mode)

def totals(a,b,y):
    # All knots are projected onto the domain, which is the entire line for missing outcomes.
    assert np.isfinite(a).all() and np.isfinite(b).all() and not np.isinf(y).any()
    present=np.isfinite(y)
    m=int(present.sum())
    n=len(y)
    assert 0<m<=n and a.shape==b.shape==(n,3)
    allknots=np.column_stack([a,b])
    lo=np.where(present,y-.5,allknots.min(axis=1))
    hi=np.where(present,y+.5,allknots.max(axis=1))
    pts=np.clip(allknots,lo[:,None],hi[:,None])
    order=np.argsort(pts,axis=1)
    jumps=np.array([2,2,2,-2,-2,-2])[order]
    knots=np.column_stack([lo,np.take_along_axis(pts,order,axis=1),hi])
    d0=(abs(a-lo[:,None])-abs(b-lo[:,None])).sum(axis=1)
    changes=np.diff(knots,axis=1)*np.column_stack([np.zeros(n),np.cumsum(jumps,axis=1)])
    values=(d0[:,None]+np.column_stack([np.zeros(n),np.cumsum(changes,axis=1)]))/3.
    np.testing.assert_allclose(values[:,-1],(abs(a-hi[:,None])-abs(b-hi[:,None])).mean(axis=1),rtol=0,atol=1e-11)
    low=values.min(axis=1)
    high=values.max(axis=1)
    observed=(abs(a[present]-y[present,None])-abs(b[present]-y[present,None])).mean(axis=1)
    missing_min=low[~present].sum()/n
    missing_max=high[~present].sum()/n
    separate=abs(a[~present]-b[~present]).sum()/(3*n)
    assert -separate <= missing_min+TOL and missing_min <= missing_max and missing_max<=separate+TOL
    return dict(hours=n,observed=m,gain=float(observed.mean()),missing_min=missing_min,missing_max=missing_max,
        separate_max=separate, low=observed.sum()/n+missing_min,high=observed.sum()/n+missing_max,
        stressed_low=low.mean(),stressed_high=high.mean())

def group(c):
    return {name:float((np.sum if name in ("hours","observed") else np.mean)([r[name] for r in c])) for name in c[0]}

def check(mode):
    root,y,base,b=source(mode)
    ref=root/f"missing-{mode}.json"
    report=json.loads(ref.read_text())
    assert set(base)==set(report)
    n=(52 if mode=="legacy" else 18)*168
    assert y.shape[0]==14 and n<=y.shape[1]<n+168
    def cast(x):
        return x[:,:n].astype("f8" if mode=="flux" else "f4").astype(float)
    worst=0.
    comparisons=0
    def test(q,z):
        nonlocal worst,comparisons
        assert q.keys()==z.keys()
        for name,val in q.items():
            err=abs(val-z[name])
            assert err<TOL,(name,val,z[name])
            comparisons+=1
            worst=max(worst,err)
    for label,a in base.items():
        rows=[totals(x,v,t) for x,v,t in zip(cast(a),cast(b),cast(y),strict=True)]
        got=report[label]
        assert set(got["by_city"])==set(CITIES)
        for city,d in zip(CITIES,rows,strict=True):
            test(d,got["by_city"][city])
        test(group(rows),got["all"])
        test(group(rows[:4]),got["br"])
    result=dict(worst=worst,checks=comparisons,hash=sha(ref))
    immutable_json(root/f"missing-{mode}-audit.json",result)
    print(mode,result)

if __name__=="__main__":
    assert __debug__
    check(sys.argv[1])
