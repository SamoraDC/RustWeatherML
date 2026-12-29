"""Independent interval calculation. Shared truth per station-hour.
Cross-check Rust in a second pass, using the same exact decimal serialization.
"""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import OUT,ROOT,CITIES,TRIAL,TIMES,SCORE,array,arms,dump,sha
from bridge_review import read,FULL
from transport_audit import inputs

DEST=OUT/"instrument"
R=0.5
METRICS=["mae","mse","hits"]
BAND=["min","reported","uniform","max"]

def hours_41():
    t=TIMES[SCORE:SCORE+FULL+6]
    groups,_=read("predictions.csv",1)
    y=array("obs")[:,SCORE:SCORE+len(t),0]
    raw=np.full((14,len(t),6),np.nan)
    improved=raw.copy()
    for j in range(6):
        sl=slice(j+1,FULL+j+1)
        raw[:,sl,j]=groups["base"][:,:FULL,j]
        improved[:,sl,j]=groups["full"][:,:FULL,j]
        z=groups["truth"][:,:FULL,j]
        ok=np.isfinite(z)
        assert np.array_equal(z[ok],y[:,sl][ok])
    return t,y,raw,improved

def cases():
    old=arms()
    y=array("obs")[...,0]
    n=52*168
    joint=np.logical_and.reduce([np.isfinite(x[:,:n]) for x in old.values()])
    yield "legacy",(TIMES[:n],y[:,:n],np.where(joint,old["v3"][:,:n],np.nan),np.where(joint,old["J1"][:,:n],np.nan))
    yield "bridge",hours_41()
    rev=inputs()
    yield "revisions",(TIMES[TRIAL:],y[:,TRIAL:],rev["anchor"],rev["full"])

def oracle(yy,old,new,flag,r=R):
    # Exhaustive sweep of the piecewise linear knots and all open gaps.
    # Here the operands remain matrices. Signed sums over leads precede
    # the extrema, so the adversary never invents a different physical
    # observation for each verification horizon.
    a=np.where(flag,old-yy[:,None],0.)
    b=np.where(flag,new-yy[:,None],0.)
    count=flag.sum()
    assert count>0
    def risk(z):
        x=a-z;v=b-z
        return np.stack([np.sum(abs(x)-abs(v),axis=1),np.sum(x*x-v*v,axis=1)],1)
    def hits(z):
        def inside(x): return ((x-1<=z)&(z<=x+1)).sum(1)
        return inside(b)-inside(a)
    at=risk(0.)
    raw=hits(0.)
    flat=np.column_stack([a,b,a-1,a+1,b-1,b+1,np.full((len(yy),2),[-r,r])])
    vertices=np.sort(np.clip(flat,-r,r),1)
    last=vertices[:,0:1]
    lower=upper=risk(last)
    h_lo=h_hi=hits(last)
    area=0.
    h_area=0.
    for z in np.hsplit(vertices[:,1:],vertices.shape[1]-1):
        val=risk(z)
        lower=np.minimum(lower,val)
        upper=np.maximum(upper,val)
        # Trapezoidal integration on each linear segment, midpoint on
        # the constant hit count. Interior points are evaluated in extended precision.
        gap=z-last
        area=area+.5*gap*(val+risk(last))
        edge=hits(z)
        middle=hits((last.astype(np.longdouble)+z)/2.)
        h_area=h_area+gap[:,0]*middle
        h_lo=np.minimum(h_lo,np.minimum(edge,middle))
        h_hi=np.maximum(h_hi,np.maximum(edge,middle))
        last=z
    # A shift in the squared-error difference is linear, so symmetric
    # averaging must leave it unchanged.
    ranges=np.stack([lower,at,area/(2*r),upper],axis=-1).sum(0)/count
    np.testing.assert_allclose(ranges[1,1],ranges[1,2],rtol=0,atol=1e-12)
    h=np.array([h_lo.sum(),raw.sum(),h_area.sum()/(2*r),h_hi.sum()])/count
    return np.vstack([ranges,h])

def summarize(name,values,operation,expected=None):
    times,y,a,b=values
    a=a.astype(float)
    b=b.astype(float)
    y=y.astype(float)
    assert a.shape==b.shape and a.shape[:2]==y.shape and y.shape==(14,len(times))
    assert not np.isinf(a+b).any() and not np.isinf(y).any()
    assert np.all(np.diff(times.astype(int))==1)
    flag=np.isfinite(a+b+y[:,:,None])
    labels=flag.any(2)
    records=flag.sum((1,2))
    total=int(records.sum())
    if expected is not None: assert total==expected,(name,total,expected)
    root=DEST/name
    csv=root.with_suffix(".csv")
    if operation=="write":
        DEST.mkdir(exist_ok=True)
        temp=csv.with_suffix(".part")
        with temp.open("w") as f:
            for i in range(14):
                j,k=np.nonzero(flag[i])
                keys=np.column_stack((np.full(len(j),i),times.astype(int)[j],k+1,y[i,j],a[i,j,k],b[i,j,k]))
                np.savetxt(f,keys,fmt="%d,%d,%d,%.17g,%.17g,%.17g")
        if csv.exists():
            assert sha(csv)==sha(temp)
            temp.unlink()
        else:temp.rename(csv)
        print(name,total,int(labels.sum()))
        return
    assert operation=="check"
    actual=np.loadtxt(root.with_suffix(".out"),delimiter=",")
    assert actual.shape==(14,15)
    assert np.array_equal(actual[:,:3],np.column_stack((np.arange(14),labels.sum(1),records)))
    computed=np.stack([oracle(y[i],a[i],b[i],flag[i]) for i in range(14)])
    output=actual[:,3:].reshape(14,3,4)
    err=abs(output-computed)
    np.testing.assert_allclose(output,computed,rtol=0,atol=2e-11,err_msg=name)
    assert (computed[:,:,0]<=computed[:,:,1]+1.e-13).all() and (computed[:,:,3]>=computed[:,:,1]-1.e-13).all()
    info={}
    for i,city in enumerate(CITIES):
        z=y[i][labels[i]]
        info[city]=dict(paired=int(records[i]),reports=len(z),whole=float(np.mean(z==np.rint(z))),
            tenth=float(np.mean(abs(z*10-np.rint(z*10))<1e-4)),values=output[i])
    def summary(ids):
        q=output[ids].mean(axis=0)
        return {key:dict(zip(BAND,v)) for key,v in zip(METRICS,q)}
    take=np.arange(14)
    result=dict(source=sha(csv),pairs=total,reports=int(labels.sum()),error=err.max(),stations=info,
                all=summary(take),br=summary(take[:4]),other=summary(take[4:]),
                leave_one={s:summary(take[take!=i]) for i,s in enumerate(CITIES)})
    print(name,result["all"],result["error"],flush=True)
    return result

if __name__=="__main__":
    mode=sys.argv[1]
    expected={"legacy":360654,"bridge":233121,"revisions":124971}
    checks={name:summarize(name,arrays,mode,expected[name]) for name,arrays in cases()}
    if mode=="check":dump(checks,"instrument")
