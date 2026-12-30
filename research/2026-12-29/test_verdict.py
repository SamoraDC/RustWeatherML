"""Exercise the 51v loader with artificial files in a disposable private directory.
This test never dispatches the 'separated' action. No reads of real weather records.
"""
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np
from scipy.special import ndtri

sys.path.insert(0,str(Path(__file__).resolve().parent))
import verdict_check as vc

S=vc.SHAPE

def setup(root):
    vc.ROOT=root
    vc.R35=root/"replica"
    vc.R35.mkdir()
    vc.R48=root/"replacement"
    vc.DEST=vc.R48/"toy"
    vc.DEST.mkdir(parents=True)
    assert vc.R35.is_relative_to(root) and vc.DEST.is_relative_to(root)
    staged={}
    def pin(name,path):
        staged.setdefault(name,[]).append(vc.digest(path)+"  "+str(path.relative_to(root)))
    def binary(name,path,data,offset=0):
        with path.open("xb") as f:
            if offset:
                shape=(vc.N,8760,*data.shape[2:])
                arr=np.memmap(path,mode="w+",dtype="<f8",shape=shape)
                arr[:,offset:]=data
                arr.flush()
                del arr
            else:
                data.astype("<f8",copy=False).tofile(f)
        pin(name,path)
    def csv(name,path,cols,x,fmt):
        assert x.shape==(*S,len(cols.split())+1)
        with path.open("x") as f:
            f.write("city,hour,lead,truth,"+",".join(cols.split())+"\n")
            prefixes=[str(t)+","+str(i+1)+"," for t in vc.DATES for i in range(3)]
            for k,city in enumerate(vc.CITIES):
                for prefix,row in zip(prefixes,x[k].reshape(-1,x.shape[-1]),strict=True):
                    f.write(city+","+prefix+fmt%tuple(row)+"\n")
        pin(name,path)
    a=vc.artificial()
    a[...,:3]=a[...,:3].astype("f4")
    for j in (3,23):a[...,j:j+2]=a[...,j:j+2].astype("f4")
    a[8,...,23:]=a[8,...,3:23]
    y=a[...,0]
    b=a[...,[0,1,1,2,2,1,1]]
    csv("review35",vc.R35/"paired-trial.csv",vc.LEGACY,b,",".join(["%.9g"]*7))
    pts=a[...,[0,3,1,2,5,9,11,13,15,17]]
    csv("h51-verdict",vc.DEST/"point.csv",vc.SAVED,pts,",".join(["%.17g"]*10))
    vc.save(vc.DEST/"verdict.json","{}")
    pin("h51-verdict",vc.DEST/"verdict.json")
    target=np.empty((vc.N,vc.H,3))
    target[...,0]=np.arange(vc.N)[:,None]
    target[...,1]=vc.DATES.astype(int)
    target[...,2]=y[...,0]
    start=8760-vc.H
    binary("h51-verify",vc.DEST/"thermometer-8760.bin",target,start)
    for j,name in enumerate(["lagged","lag2"]):
        q=a[...,3+20*j:23+20*j]
        ref=np.stack([y,*([q[...,0]]*4),q[...,0],q[...,1]],axis=-1)
        csv("replay-r48",vc.R48/(name+".csv"),vc.REF,ref,",".join(["%.9g"]*7))
        x=np.zeros((*S,49),dtype="<f8")
        x[...,0]=np.arange(vc.N)[:,None,None]
        x[...,1]=vc.DATES.astype(int)[None,:,None]
        x[...,2]=np.arange(1,4)
        x[...,3]=np.where(np.arange(vc.N)==8,24,1+j)[:,None,None]
        x[...,21:23]=q[...,2:4]
        binary("h51-forecast",vc.DEST/f"input-8760-{j}.bin",x,start)
        del x
        pred=np.zeros((*S,6,27),dtype="<f8")
        score=np.zeros((*S,6,2),dtype="<f8")
        pred[...,0]=q[...,4:16:2]
        for ix,k in enumerate([3,4,2,5]):
            pred[...,1,k]=q[...,16+ix]
        score[...,1]=q[...,5:16:2]
        score[...,0]=np.where(np.isnan(score[...,1]),np.nan,.5)
        binary("h51-forecast",vc.DEST/f"forecast{j}.bin",pred)
        binary("h51-verify",vc.DEST/f"scores{j}.bin",score)
        del pred,score
    for name,lines in staged.items():
        vc.save(vc.R35/(name+"-freeze.sha256"),"\n".join(lines)+"\n")
    return a

def flags(a):
    expected={}
    q=a[...,3:23]
    y=a[...,0]
    p=q[...,6]
    r=q[...,0]
    ok=np.isfinite(y)
    def mean(x):
        return np.nanmean(np.where(ok,x,np.nan),axis=(1,2)).mean()
    def effect(b,c):
        return 100*np.mean(1-np.nansum(c,axis=(1,2))/np.nansum(b,axis=(1,2)))
    def losses(z,mae):
        if mae:return [abs(z[...,k]-y) for k in [0,2,4,6,8,10,12,14]]
        return [vc.normal(z[...,0]-y,z[...,1]),vc.normal(z[...,2]-y,z[...,3]),*[
            z[...,k] for k in [5,7,9,11,13,15]]]
    ref=vc.ref(a)
    week=[]
    city=[]
    pv=[]
    for k in ["mae","crps"]:
        mae=k=="mae"
        b=losses(q,mae)
        late=losses(a[...,23:],mae)
        xr=np.nansum(b[0].reshape(vc.N,vc.K,-1),axis=2)
        yr=np.nansum(b[3].reshape(vc.N,vc.K,-1),axis=2)
        col=(xr-yr).sum(1)>0
        row=((xr-yr)/xr.sum(1)[:,None]).sum(0)>0
        week.append(row)
        city.append(col)
        root="primary."+k+".all."
        pv.append(ref[root+"p"])
        tests=dict(minimum=ref[root+"gain"]>=.5,student=ref[root+"ci.0"]>0,
            bootstrap=ref[root+"bootstrap.0"]>0,cities=col.sum()>=10,
            weeks=row.sum()>=12,br=effect(b[0][:4],b[3][:4])>0,
            each_lead=min(effect(b[0][...,j:j+1],b[3][...,j:j+1]) for j in range(3))>0,
            pilot=effect(b[1],b[3])>0,logistic=effect(b[2],b[3])>0,
            static=effect(b[4],b[3])>0,magnitude=effect(b[5],b[3])>0,
            no_old_gain=effect(b[4],b[6])<=0,no_residual_gain=effect(b[2],b[7])<=0,
            delayed=effect(late[0],late[3])>=0)
        expected.update({k+"."+key:v for key,v in tests.items()})
    def rms(m):
        return np.mean(np.sqrt(np.nanmean((y-m)**2,axis=(1,2))))
    joint=dict(p_threshold=max(pv)<.01,both_in_ten_cities=(city[0]&city[1]).sum()>=10,
        both_in_twelve_weeks=(week[0]&week[1]).sum()>=12,
        v3=effect(abs(y-a[...,1]),abs(y-p))>=.5,J1=effect(abs(y-a[...,2]),abs(y-p))>=0,
        rmse=rms(p)<=rms(r),within_one=mean(abs(p-y)<=1)>=mean(abs(r-y)<=1),complete=True)
    for z,pct in enumerate([80,95]):
        lev=pct/100
        dev=ndtri(.5+.5*lev)*q[...,1]
        def assess(lo,hi):
            c=abs(mean((y>=lo)&(y<=hi))-lev)
            return c,mean(hi-lo+2*np.maximum(np.maximum(y-hi,lo-y),0)/(1-lev))
        c0,s0=assess(r-dev,r+dev)
        c1,s1=assess(q[...,16+2*z],q[...,17+2*z])
        joint[f"p{pct}_coverage"]=c1<=c0
        joint[f"p{pct}_score"]=s1<=s0
    expected.update({"joint."+k:v for k,v in joint.items()})
    assert len(expected)==40
    return {"decision_gate.checks."+k:float(v) for k,v in expected.items()}

def must_fail(callback):
    try:
        callback()
    except (AssertionError,ValueError):
        return
    raise RuntimeError("counterexample accepted")

def test():
    assert __debug__
    with TemporaryDirectory(prefix="h51-test-",dir=vc.OUT) as base:
        a=setup(Path(base))
        b=vc.risks()
        vc.same(a,b)
        rust=vc.call(b)
        targets=flags(a)
        check=vc.compare(targets,rust)
        assert 0<sum(targets.values())<40
        vc.deliver(rust)
        for stem,count in [("station-lead",42),("week-contributions",18)]:
            assert len((vc.DEST/(stem+".csv")).read_text().splitlines())==count+1
        # A tiny change in a source after the verdict must invalidate the run.
        with (vc.DEST/"point.csv").open("ab") as f:f.write(b"\n")
        must_fail(vc.risks)
        print(f"roundtrip {a.size} fields, checks {check}, 42 cells, 18 weeks. Tampering refused.")

if __name__=="__main__":
    if not __debug__:raise RuntimeError("enabled checks required")
    test()
