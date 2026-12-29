"""51q. Fixed forecasts on the hours without an observation.
The Rust input omits all targets. Re-evaluate extrema independently using
a closed integral at the pilot centre and antiderivatives within each bin.
"""
from pathlib import Path
import sys,json
import numpy as np
from scipy.special import expit,ndtr,logit
sys.path.insert(0,str(Path(__file__).resolve().parent))
from flux_audit import Panel, START, TEST, HOURS, A, ARMS, physical, filehash
from schedule_review import immutable_json
from study import CITIES
from measure import normal_losses

K=np.arange(21)/20
SLOT=ARMS.index("full")
TOL=1e-8

def split(panel):
    # The usual H51 exposure order is enforced by requiring the earlier
    # verification audit, read-only weights and exact frozen predictions.
    root=panel.path
    review=json.loads((root/"audit-verify.json").read_text())[0]
    assert review["forecast_sha256"]==filehash(root/"forecast0.bin")
    assert review["scores_sha256"]==filehash(root/"scores0.bin")
    p=panel.inputs(HOURS,0)[:,TEST:]
    y=panel.targets(HOURS)[:,TEST:]
    f=panel.forecasts(0)[...,SLOT,:]
    if panel.simulated:
        missing=np.broadcast_to((np.arange(y.shape[1])%24==0),y.shape)
        gauss=p[...,21:23]
    else:
        from flux_review import load
        labels,values,sd,_,_=load(panel,0)
        np.testing.assert_array_equal(y,labels[...,0])
        missing=~np.isfinite(y)
        gauss=np.stack([values["lagged"],sd["lagged"]],axis=-1)
        assert (root/"verdict.json").is_file(), "finish standard H51 evaluation first"
    assert gauss.shape==(*y.shape,3,2) and np.isfinite(gauss).all() and np.min(gauss[...,1])>0
    site,hour=np.nonzero(missing)
    count=252 if panel.simulated else 679
    assert len(site)==count
    keys=np.stack([np.broadcast_to(v[:,None],(count,3)) for v in (site,hour)],axis=-1)
    leads=np.broadcast_to(np.arange(1,4),(count,3))
    valid=np.broadcast_to((START+TEST+hour)[:,None],leads.shape)
    data=np.concatenate([keys,leads[...,None],valid[...,None],gauss[missing],p[missing][:,:,21:],f[missing]],axis=-1)
    assert data.shape==(count,3,61) and np.isfinite(data).all()
    return data.astype("<f8"),missing,y,gauss


def reference(m,s,t):
    v=(t-m)/s
    return ((t-m)*(2*ndtr(v)-1)+s*(np.sqrt(2/np.pi)*np.exp(-v*v/2)-1/np.sqrt(np.pi)))


def integral(d):
    """CRPS at rank .5 and a primitive of its slope away from rank .5.
    In each cell with F=a+b*u, the score integrand is (a+b*u)^2/(u*(1-u))
    on the left of the target and ((a-1)+b*u)^2/(u*(1-u)) on the right.
    Rightmost and leftmost logarithms have exactly zero coefficients at infinity.
    """
    assert d.ndim==2 and d.shape[1]==20
    assert np.max(abs(d.sum(axis=1)-20))<1e-10
    offsets=np.column_stack([np.zeros(len(d)),np.cumsum(d[:,:-1],axis=1)/20])-K[:-1]*d
    a=offsets-(K[:-1]>=.5)
    assert np.max(abs(a[:,0]))==0 and np.max(abs(a[:,-1]+d[:,-1]))<1e-12
    u=np.diff(np.log(np.r_[1.,K[1:]]))
    v=np.diff(np.log(np.r_[1-K[:-1],1.]))
    center=((a*a)*u-(a+d)**2*v-d*d/20).sum(axis=1)
    # Integrate 2F-1 with respect to the standardized temperature.
    anchor=logit(np.r_[K[1],K[1:-1]])
    steps=np.diff(anchor)
    logs=np.diff(np.logaddexp(0.,anchor))
    movement=(2*offsets[:,:-1]-1)*steps+2*d[:,:-1]*logs
    at_anchor=np.column_stack([np.zeros(len(d)),np.cumsum(movement,axis=1)])
    at_anchor+=center[:,None]-at_anchor[:,10:11]
    return offsets,anchor,at_anchor


def check(panel,data,missing,y,gauss):
    root=panel.path
    raw=json.loads((root/"gap-bounds.json").read_text())
    assert len(raw)==len(data)
    def field(k):return np.array([v[k] for v in raw])
    def point(k,v):return np.array([w[k][v] for w in raw])
    np.testing.assert_array_equal(field("city"),data[:,0,0])
    np.testing.assert_array_equal(field("hour"),data[:,0,1])
    low=field("low")
    high=field("high")
    minimum=point("min","d")
    maximum=point("max","d")
    slack=np.concatenate([minimum-low,high-maximum])
    assert np.min(slack)>=0 and np.max(slack)<=1e-5+1e-14
    assert np.all(field("tail")>=0)
    left,right=point("left","t"),point("right","t")
    assert np.all(left<right)
    m,s,c,t=data[...,4:8].reshape(-1,4).T
    scale=A*t
    d=data[...,41:].reshape(-1,20)
    offset,anchor,values=integral(d)
    idx=np.arange(len(m))
    def evaluate(samples):
        v=np.repeat(samples,3)
        z=(v-c)/scale
        cells=np.minimum((20*expit(z)).astype(int),19)
        adj=anchor[cells]
        measured=values[idx,cells]+(2*offset[idx,cells]-1)*(z-adj)+2*d[idx,cells]*(np.logaddexp(0.,z)-np.logaddexp(0.,adj))
        candidate=scale*measured
        assert np.min(candidate)>0 and np.isfinite(candidate).all()
        g=reference(m,s,v)
        return (g-candidate).reshape(-1,3).mean(1),candidate

    worst=0.
    quad=0.
    probes=0
    def inside(scores):
        assert np.isfinite(scores).all()
        assert np.all(scores<=high+TOL) and np.all(scores>=low-TOL)
    for key in ("left","right","min","max"):
        probe=point(key,"t")
        score,candidate=evaluate(probe)
        inside(score)
        worst=max(worst,float(np.max(abs(score-point(key,"d")))))
        probes+=len(score)
        if key in ("min","max"):
            # Numerical integral in physical units on a fixed grid of sites and leads.
            for i in np.linspace(0,len(candidate)-1,12,dtype=int):
                actual=physical(c[i],t[i],probe[i//3],d[i])
                quad=max(quad,float(abs(candidate[i]-actual)))
    assert worst<=TOL and quad<=TOL,(worst,quad)
    for u in np.r_[-2.,-.2,np.linspace(0,1,129),1.25,3.]:
        score,_=evaluate(left+(right-left)*u)
        inside(score)
        probes+=len(score)
    result=dict(rows=len(data),checked=probes,witness_error=worst,quadrature_error=quad,
                max_tail=float(max(field("tail"))),max_slack=float(np.max(slack)),
                evals=int(field("evals").sum()),inputs=filehash(root/"gap-input.bin"),
                evidence=filehash(root/"gap-bounds.json"))
    if not panel.simulated:
        actual=np.broadcast_to(y[...,None],gauss[...,0].shape)
        base=normal_losses(gauss[...,0],gauss[...,1],actual,gauss[...,0])["crps"]
        full=panel.scores(0)[...,SLOT,1]
        change=(base-full).mean(-1)
        assert np.array_equal(np.isfinite(change),~missing)
        n=y.shape[1]
        names=["gain","low","high","witness_min","witness_max"]
        records=[]
        for i in range(len(CITIES)):
            sel=field("city")==i
            assert sel.sum()==missing[i].sum()
            observed=np.nansum(change[i])
            row=dict(gain=float(np.nanmean(change[i])))
            for name,value in zip(names[1:],(low,high,minimum,maximum),strict=True):
                row[name]=float((observed+value[sel].sum())/n)
            assert row["low"]<=row["witness_min"] and row["witness_max"]<=row["high"]
            records.append(row)
        def group(l):return {k:float(np.mean([r[k] for r in l])) for k in names}
        result.update(by_city=dict(zip(CITIES,records,strict=True)),all=group(records),br=group(records[:4]))
    immutable_json(root/"gap-check.json",result)
    print("bounds", {k:v for k,v in result.items() if k not in ("inputs","evidence","by_city")})

def main(mode,stage):
    p=Panel(mode)
    data,mask,y,gauss=split(p)
    path=p.path/"gap-input.bin"
    if stage=="prepare":
        with path.open("xb") as f:f.write(data.tobytes())
        print(data.shape,filehash(path))
    else:
        assert stage=="check" and path.read_bytes()==data.tobytes()
        check(p,data,mask,y,gauss)

if __name__=="__main__":
    assert __debug__
    main(*sys.argv[1:])
