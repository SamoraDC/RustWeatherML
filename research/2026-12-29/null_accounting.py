"""51h. A decomposition of previously specified controls. No selection or forecast.
All terms in this script are percentages of the uncentered baseline MSE.
"""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from flux_audit import save, Panel, ARMS, HOURS, TEST
from study import OUT, TRIAL, CITIES, TIMES, array, sha

def groups(mask):
    c,t,k=np.where(mask)
    month=TIMES[TRIAL:].astype("datetime64[M]").astype("i8")
    key=((c*3+k)*12+(month[t]-month.min()))*24 + t%24
    return np.unique(key,return_inverse=True)[1]

def split(y,z,g,cartesian=False):
    assert y.shape==z.shape==g.shape and y.ndim==1
    assert np.isfinite(y).all() and np.isfinite(z).all()
    unit=100/np.sum(y*y)
    n=np.bincount(g)
    assert np.min(n)>0
    sy=np.bincount(g,weights=y)/n
    sz=np.bincount(g,weights=z)/n
    by=y-sy[g]
    bz=z-sz[g]
    y0=y.mean()
    z0=z.mean()
    center=float(len(y)*z0*(2*y0-z0)*unit)
    group=float(np.sum(n*(sz-z0)*(2*(sy-y0)-(sz-z0)))*unit)
    dated=float(2*np.sum(by*bz)*unit)
    cost=-float(np.sum(bz*bz)*unit)
    gain=float((np.sum(y**2)-np.sum((y-z)**2))*unit)
    assert abs(center+group+dated+cost-gain)<1e-9
    paired=center+group+cost
    cart=None
    if cartesian:
        order=np.argsort(g,kind="stable")
        bounds=np.r_[0,np.cumsum(n)]
        total=0.
        for lo,hi in zip(bounds[:-1],bounds[1:]):
            ix=order[lo:hi]
            truth=y[ix,None]
            pred=z[ix][None,:]
            total+=np.sum(truth**2-(truth-pred)**2)/len(ix)
        cart=float(unit*total)
        assert abs(cart-paired)<1e-9
    return dict(rows=len(y),groups=len(n),level=center,between=group,association=dated,
                variation_cost=cost,overall=gain,mean_all_pairs=paired,explicit=cart)

def fixed():
    ref=json.loads((OUT/"input-review.json").read_text())
    meta=json.loads((OUT/"inputs.json").read_text())
    path=OUT/"inputs.f32"
    assert sha(path)==ref["source"]
    keys=[p+"/"+name for p in ("tree","network") for name in meta[p]]
    assert set(keys)==set(ref["columns"]) and len(keys)==109
    grid=np.memmap(path,mode="r",dtype="<f4",shape=(14,len(TIMES),3,len(keys)))
    y=array("obs")[...,:1].astype(float)-grid[...,keys.index("tree/mean")]
    t=TRIAL-7*24
    observed=np.isfinite(y[:,TRIAL:])
    g=groups(observed)
    before=y[:,:t].reshape(-1)
    after=y[:,TRIAL:][observed]
    def rotate(a,times):
        # Independent modular indexing. End fragments are rotated only within
        # the observed part of one calendar month.
        months=times.astype("datetime64[M]")
        ix=np.arange(len(times))
        for m in np.unique(months):
            pos=np.flatnonzero(months==m)
            assert len(pos)%24==0
            ix[pos]=pos[0]+(pos-pos[0]-13*24)%len(pos)
        assert (months[ix]==months).all() and ((ix-np.arange(len(times)))%24==0).all()
        return a[:,ix]
    def check(x,w,info,full):
        x=np.asarray(x,dtype=float).reshape(-1)
        w=np.asarray(w,dtype=float).reshape(-1)
        have=np.isfinite(x)&np.isfinite(before)
        missing=np.isfinite(before)&~np.isfinite(x)
        fallback=np.mean(before[missing]) if np.any(missing) else np.nanmean(before)
        if np.any(have):
            x0=x[have].mean()
            y0=before[have].mean()
            dx=x[have]-x0
            beta=np.dot(dx,before[have]-y0)/np.dot(dx,dx) if np.std(x[have])>1e-8 else 0.
        else:
            x0=y0=beta=0.
        pred=np.where(np.isfinite(w),y0+beta*(w-x0),fallback)
        out=split(after,pred,g,full)
        out["error"]=abs(out["overall"]-info["variance_removed"])
        assert out["error"]<1e-7,(info["variance_removed"],out)
        assert (info["train"],info["test"])==(int(np.isfinite(before).sum()),len(after))
        return out
    rot1=rotate(y[:,:t],TIMES[:t])
    rot2=rotate(y[:,TRIAL:],TIMES[TRIAL:])
    result={"controls":{
        "planted":check(before,after,ref["positive_control"],True),
        "rotated":check(rot1,rot2[observed],ref["negative_control"],True)},
        "columns":{},"source":ref["source"]}
    for i,h in enumerate(keys):
        result["columns"][h]=check(grid[:,:t,:,i],grid[:,TRIAL:,:,i][observed],ref["columns"][h],False)
    print(result["controls"])
    print("max absolute difference in percentage points",max(s["error"] for s in result["columns"].values()))
    save(OUT/"controls.json",result)

def flux(mode):
    p=Panel(mode)
    out={}
    assert TEST==TRIAL
    y=p.targets(HOURS)[:,TRIAL:,None]
    for extra in (0,1):
        forecasts=p.forecasts(extra)[...,0]
        mask=np.isfinite(forecasts[...,0]+y)
        assert np.isfinite(forecasts).all()
        g=groups(mask)
        truth=(y-forecasts[...,0])[mask]
        out[str(extra)]={name:split(truth,(forecasts[...,k]-forecasts[...,0])[mask],g)
                         for k,name in enumerate(ARMS) if k}
    save(p.path/"controls.json",out)
    print(mode,out["0"]["full"])

if __name__=="__main__":
    assert __debug__ and len(sys.argv)==2
    arg=sys.argv[1]
    fixed() if arg=="fixed" else flux(arg)
