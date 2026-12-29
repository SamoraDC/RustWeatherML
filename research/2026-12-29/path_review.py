"""L5. Independently rebuild the calendar, sampled paths and verification targets."""
from pathlib import Path
from zoneinfo import ZoneInfo
from datetime import datetime, timezone, timedelta
import sys, csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import OUT, SCORE, TRAIN, TIMES, regions, paired, short, array, arms, dump
from spreads import forecasts
import numpy as np

ZONES=["America/Sao_Paulo"]*4+["America/New_York","America/Los_Angeles","Europe/London",
       "Europe/Berlin","Europe/Oslo","Asia/Tokyo"]+["Asia/Shanghai"]*3+["Asia/Dubai"]
N=(len(TIMES)-SCORE)//24
shape=(14,N,3)
LABELS=["uniform","weather","other","thin"]


def events(t):
    return np.stack([t.max(-1)>=30,t.min(-1)<10,(t[...,:-3]-t[...,3:]).max(-1)>=3],-1)


def verify():
    obs=array("obs")[:,:,0].astype(float)
    _,_,sd=forecasts()
    sd=sd.astype(float)
    m=arms()["J1"].astype(float)
    y=np.full((14,N,24),np.nan)
    prediction=np.full((*shape,4,9),np.nan)
    eligible=set()
    pool=[]
    test={}
    start=datetime(2025,2,1,tzinfo=timezone.utc)
    utc_last=start+timedelta(hours=len(TIMES))
    for i,z in enumerate(ZONES):
        tz=ZoneInfo(z)
        for d in range(365):
            local=(start+timedelta(days=d)).replace(tzinfo=tz)
            b=local.astimezone(timezone.utc)
            f=(local+timedelta(days=1)).astimezone(timezone.utc)
            if f-b!=timedelta(hours=24) or b<start or f>utc_last: continue
            t=int((b-start)/timedelta(hours=1))
            idx=np.s_[i,t:t+24]
            if t+24<=TRAIN and np.isfinite(obs[idx]).all():
                err=25*(obs[idx][:,None]-m[idx])/sd[idx]
                pool.append(np.sign(err)*np.minimum(np.floor(np.abs(err)+.5),127)/25)
            if t>=SCORE and d>=SCORE//24:
                h=d-SCORE//24
                y[i,h]=obs[idx]
                test[i,h]=(t,local.date().isoformat())
                for l in range(3):
                    for a in range(4):
                        eligible.add((i,h,l,a))
    for row in csv.DictReader((OUT/"paths.csv").open()):
        i,t,l,a=[int(row[k]) for k in ("city","start","lead","arm")]
        h=int((np.datetime64(row["local_date"])-np.datetime64("2025-10-01"))/np.timedelta64(1,"D"))
        key=(i,h,l-1,a)
        assert test[i,h]==(t,row["local_date"]) and key in eligible
        eligible.remove(key)
        prediction[key]=[float(row[k]) for k in ["min10","min50","min90","max10","max50","max90","hot","cold","drop"]]
        assert np.isfinite(prediction[key]).all()
    assert not eligible
    pool=np.array(pool)
    for a,k in [(0,200),(3,150)]:
        sel=pool[np.arange(k)*len(pool)//k]
        for (i,h),(t,_) in test.items():
            idx=np.s_[i,t:t+24]
            paths=m[idx]+sd[idx]*sel
            prob=events(paths.swapaxes(1,2)).mean(0)
            q=[np.quantile(arr,[.1,.5,.9],axis=0).T for arr in (paths.min(1),paths.max(1))]
            rebuilt=np.concatenate([*q,prob],axis=-1)
            assert np.allclose(prediction[i,h,:,a],rebuilt,atol=1e-9,rtol=0)
    return y,prediction,len(pool),len(test)


def safe_regions(a,b,**kw):
    try:
        return regions(a,b,**kw)
    except ValueError as exc:
        if "insufficient positive baseline" not in str(exc):
            raise
        return {"unavailable":str(exc)}


def score():
    y,p,nfit,ntest=verify()
    obs=np.isfinite(y).all(-1)
    counts=events(y[obs]).sum(0)
    ok=np.logical_and.reduce([obs[:,a:b].any(1) for a,b in [(0,31),(31,61),(61,92),(92,N)]])
    assert np.flatnonzero(~ok).tolist()==[2]
    q=p[...,:6].reshape(*shape,4,2,3)
    target=np.stack([y.min(-1),y.max(-1)],axis=-1)[:,:,None,None,:]
    lo,mid,hi=q[...,0],q[...,1],q[...,2]
    m=np.isfinite(lo)
    assert (lo[m]<=mid[m]).all() and (mid[m]<=hi[m]).all()
    valid=obs[:,:,None,None,None]
    e=np.where(valid,events(y)[:,:,None,None,:],np.nan)
    assert np.nanmax(p[...,6:])<=1+1e-12 and np.nanmin(p[...,6:])>=0.
    interval=hi-lo+10*np.maximum(0.,lo-target)+10*np.maximum(0.,target-hi)
    brier=np.square(e-p[...,6:])
    absolute=np.abs(mid-target)
    coverage=np.where(valid,(lo<=target)&(target<=hi),np.nan)
    assert np.all(np.isfinite(interval).all(axis=(2,3,4))==obs)
    report=dict(eligible_dates=ntest,full_dates=obs.sum(),by_city=obs.sum(1),archive=nfit,
                events=["max>=30","min<10","3h downward >=3"],counts=counts,counts_complete_weeks=events(y[:,:N//7*7][obs[:,:N//7*7]]).sum(0),
                coverage=np.nanmean(coverage,axis=(0,1,2)),interval_width=np.nanmean(np.where(valid,hi-lo,np.nan),axis=(0,1,2)),
                brier=np.nanmean(brier,axis=(0,1,2)),arms=LABELS)
    for metric,values in [("interval",interval),("trajectory",brier),("mae",absolute)]:
        r={}
        for a,name in enumerate(LABELS[1:],1):
            ref,b=values[:,:,:,0].mean(-1),values[:,:,:,a].mean(-1)
            x=safe_regions(ref,b,width=7)
            x["per_lead"]=[safe_regions(ref[...,l],b[...,l],width=7) for l in range(3)]
            x["fortnight"]=safe_regions(ref,b,width=14)
            x["dense_sensitivity"]={label:paired(ref[ids],b[ids],width=7) for label,ids in [
                ("all",ok),("br",ok&(np.arange(14)<4))]}
            x["dense_sensitivity"]["fortnight"]=paired(ref[ok],b[ok],width=14)
            if metric!="trajectory":
                x["per_side"]=[safe_regions(values[:,:,:,0,k],values[:,:,:,a,k],width=7) for k in range(2)]
            x["full_window"]=[np.nanmean(np.nanmean(t,axis=(1,2))) for t in (ref,b)]
            r[name]=x
            print(metric,name,short(x) or "unavailable","sensitivity",short(x["dense_sensitivity"]))
        report[metric]=r
    w=report["interval"]["weather"]
    report["L5"]=dict(threshold=w["all"]["gain"]>=1.,brazil=w["br"]["gain"]>=0.,
                      placebo=report["interval"]["other"]["all"]["gain"]<=0.)
    report["fewer_paths"]=report["interval"]["thin"]["all"]["ci"][0]>=-.10
    dump(report,"paths")
    print("tr/te",nfit,ntest,obs.sum(),"events",counts,"L5",report["L5"],"simplify",report["fewer_paths"])


if __name__=="__main__":
    score()
