"""51g. No thermometer or score inputs. Invert CDF bounds by bisection.
The two replays are fixed observations of *inputs* to a fixed predictor.
"""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit, logit
sys.path.insert(0,str(Path(__file__).resolve().parent))
from flux_audit import A, Panel, array, CITIES, START, TEST, HOURS, check, filehash, save, J

def metrics(x):
    return dict(n=len(x),mean=float(np.mean(x)),p95=float(np.quantile(x,.95)),maximum=float(np.max(x)))

def describe(x):
    d=abs(x[...,1]-x[...,0])
    width=x[...,3]-x[...,2]
    fixed=x[...,5]-x[...,4]
    assert np.min(width)>=0 and np.min(fixed)>=0
    assert np.min(width-fixed)>=-1e-9 and np.min(width-d)>=-1e-9
    return dict(two_inputs=metrics(d),whole_box=metrics(width),fixed_pilot=metrics(fixed),
                extra=metrics(np.maximum(width-d,0)),wider_by_more_than_1e_8=int(np.sum(width-d>1e-8)))

def verify(x,z,a,out):
    # Rank shift as exact integral of piecewise constant profile on the unit interval.
    edges=np.zeros((J+1,len(a)))
    edges[1:J]=(np.cumsum(a,axis=1)[:,:-1]/J).T
    center=(x[:,23:]+z[:,23:])/2
    radius=abs(x[:,23:]-z[:,23:])/2
    u0,s0=x[:,21],A*x[:,22]
    u1,s1=z[:,21],A*z[:,22]
    pilots=[(m,s) for m in (u0,u1) for s in (s0,s1)]
    def rank(u,sign):
        j=np.minimum((u*J).astype(int),J-1)
        t=(u*J-j)[:,None]
        w=edges[j]*(1-t)+edges[j+1]*t
        return u+np.einsum("ij,ij->i",center,w)+sign*np.einsum("ij,ij->i",radius,abs(w))
    def inverse(p,sign):
        l=np.zeros(len(x))
        h=np.ones(len(x))
        for _ in range(46):
            t=(l+h)/2
            left=rank(t,sign)<p
            l=np.where(left,t,l)
            h=np.where(left,h,t)
        return logit((l+h)/2)
    ref=np.zeros_like(out)
    for k,(v,m,s) in enumerate([(x,u0,s0),(z,u1,s1)]):
        # Separate inverse at ordinary knots for the unperturbed references.
        d=1+v[:,23:]@a
        c=np.column_stack((np.zeros(len(v)),np.cumsum(d,axis=1)/J))
        ii=np.arange(len(v))
        for i,p in enumerate([.1,.5,.9]):
            j=(c[:,1:]<p).sum(axis=1)
            u=j/J+(p-c[ii,j])/d[ii,j]
            ref[:,i,k]=m+s*logit(u)
        for i,y in enumerate([u0-1,u0+1],3):
            u=expit((y-m)/s)
            j=np.minimum((u*J).astype(int),J-1)
            ref[:,i,k]=c[ii,j]+(u-j/J)*d[ii,j]
    for i,p in enumerate([.1,.5,.9]):
        for j,(extreme,sign) in enumerate([(np.min,1),(np.max,-1)]):
            w=inverse(p,sign)
            ref[:,i,2+j]=extreme([m+s*w for m,s in pilots],axis=0)
            ref[:,i,4+j]=u0+s0*w
    for i,y in enumerate([u0-1,u0+1],3):
        ranks=[expit((y-m)/s) for m,s in pilots]
        for j,(extreme,sign) in enumerate([(np.min,-1),(np.max,1)]):
            ref[:,i,2+j]=rank(extreme(ranks,axis=0),sign)
            ref[:,i,4+j]=rank(ranks[0],sign)
    assert np.isfinite(ref).all() and np.isfinite(out).all()
    return check(ref[:,:3],out[:,:3],1e-8),check(ref[:,3:],out[:,3:],1e-9)

def run(mode):
    panel=Panel(mode)
    root=panel.path
    n=json.loads((root/"fit.json").read_text())["full"]["observations"]
    a=panel.profile("full",n)
    # Only frozen input files are read. No API, targets or selected dates.
    streams=[array(root/f"input-{HOURS}-{j}.bin",(panel.cities,HOURS,3,49)) for j in [0,1]]
    raw=array(root/"envelope.bin",(panel.cities,HOURS-TEST,3,33))
    keys=raw[...,:3]
    assert (keys[...,0]==np.arange(panel.cities)[:,None,None]).all()
    assert (keys[...,1]==(START+np.arange(TEST,HOURS))[None,:,None]).all()
    assert (keys[...,2]==[1,2,3]).all()
    out=raw[...,3:].reshape(panel.cities,-1,5,6)
    cats=["q10","median","q90","cold","warm"]
    by_city={}
    delta=[]
    for c in range(panel.cities):
        pair=[r[c,TEST:,:,:].reshape(-1,49) for r in streams]
        for r in pair: check(r[:,:3],keys[c].reshape(-1,3),0.)
        if panel.lags[c]==24:
            check(pair[0],pair[1],0.)
            for i in range(1,6): check(out[c,:,:,0],out[c,:,:,i],0.)
        err=verify(*pair,a,out[c])
        name=str(c) if panel.simulated else CITIES[c]
        by_city[name]={k:describe(out[c,:,i]) for i,k in enumerate(cats)}
        delta.append(err)
    arr=out.reshape(-1,5,6)
    summaries={k:describe(arr[:,i]) for i,k in enumerate(cats)}
    by_lead={str(t+1):{k:describe(arr[t::3,i]) for i,k in enumerate(cats)} for t in range(3)}
    result=dict(mode=mode,rows=len(arr),scalars=arr.size,extrema=20*len(arr),max_error=np.max(delta,axis=0).tolist(),
                metrics=summaries,by_city=by_city,by_lead=by_lead,unchanged_station=int(np.where(panel.lags==24)[0][0]),
                hashes={n:filehash(root/n) for n in ["full.flux","input-8760-0.bin","input-8760-1.bin","envelope.bin"]})
    save(root/"envelope.json",result)
    print(mode,len(arr),result["max_error"],summaries["median"])

if __name__=="__main__":
    assert __debug__ and sys.argv[1:] in (["simulated"],["separated"])
    run(sys.argv[1])
