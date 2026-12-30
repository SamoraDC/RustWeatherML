"""Fixed open-source diagnostics inspired by pp. 17–29 of the ML guide.
These univariate screens and drift classifiers cannot select a weather forecast.
"""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from scipy.stats import rankdata
from study import CITIES,TIMES,OUT,TRIAL,array,rotation,sha,dump

END=TRIAL-7*24
assert TIMES[END]==np.datetime64("2025-09-21T00")

def auc(x,y):
    good=np.isfinite(x)
    w=y[good]
    u=np.count_nonzero(w)
    v=len(w)-u
    if u*v==0:return None
    score=(rankdata(x[good])[w].sum()-u*(u+1)/2)/(u*v)
    return float(score)

def inspect_column(x,tags,keep,target):
    missing=~np.isfinite(x)
    # Both missingness and the actual value can predict the residual.
    train=keep&(~tags)
    test=keep&tags
    ok=train&(~missing)
    fallback=float(np.mean(target[train&missing])) if (train&missing).any() else float(np.mean(target[train]))
    x0=float(x[ok].mean()) if ok.any() else 0.
    sd=float(x[ok].std()) if ok.any() else 0.
    centre=float(target[ok].mean()) if ok.any() else 0.
    slope=float(((x[ok]-x0)*target[ok]).mean()/sd**2) if sd>1e-8 else 0.
    pred=np.where(missing[test],fallback,centre+slope*(x[test]-x0))
    error=target[test]-pred
    testok=test&(~missing)
    have=x[testok]
    stats={"train":int(train.sum()),"test":int(test.sum()),"missing_before":float(missing[~tags].mean()),
           "missing_after":float(missing[tags].mean()),"missing_auc":float((1+missing[tags].mean()-missing[~tags].mean())/2),
           "observed_auc":auc(x,tags),"mean_before":x0 if ok.any() else None,
           "mean_after":float(have.mean()) if len(have) else None,
           "std_before":sd if ok.any() else None,"std_after":float(have.std()) if len(have) else None,
           "slope":slope,"mae":float(np.abs(error).mean()),"rmse":float(np.sqrt(np.mean(error**2))),
           "gain":float(100*(1-np.abs(error).sum()/np.abs(target[test]).sum())),
           "variance_removed":float(100*(1-np.mean(error**2)/np.mean(target[test]**2)))}
    return stats

def drift(x,names,tags,city,week,group):
    # Linear domain classifier only. Group CV by station and by week independently.
    # Train-derived scaling (separate missing indicator), no weather outcome.
    use=[i for i,key in enumerate(names) if key.startswith("network/")]
    plans={"all":use,"no_calendar":[i for i in use if "hour" not in names[i] and "season" not in names[i]],
           "missingness_only":use}
    results={}
    for mode,cols in plans.items():
        preds=np.zeros(len(tags))
        for fold in range(4):
            test=(city if group=="city" else week)%4==fold
            train=~test
            design=np.empty((len(tags),len(cols)*(1 if mode=="missingness_only" else 2)+1),dtype=np.float32)
            design[:,0]=1.
            for j,i in enumerate(cols):
                raw=x[:,i]
                ok=np.isfinite(raw)
                design[:,j+1]=~ok
                if mode=="missingness_only":continue
                v=raw[train&ok]
                centre=float(v.mean()) if len(v) else 0.
                sd=float(v.std()) if len(v) else 1.
                design[:,j+1+len(cols)]=np.where(ok,np.clip((raw-centre)/max(sd,1e-5),-5,5),0.)
            a=design[train].astype(float)
            z=tags[train].astype(float)
            scale=np.eye(a.shape[1])*len(a)*.001
            scale[0,0]=0.
            beta=np.linalg.solve(a.T@a+scale,a.T@z)
            preds[test]=design[test]@beta
            del a,z,design
        results[mode]=auc(preds,tags)
    return results

def main():
    path=OUT/"inputs.f32"
    meta=json.loads((OUT/"inputs.json").read_text())
    keys=[part+"/"+k for part in ("tree","network") for k in meta[part]]
    assert len(set(keys))==len(keys) and meta["stations"]==CITIES and meta['start']==int(TIMES[0].astype(int))
    assert meta["rows"]==len(TIMES)*len(CITIES)*3 and path.stat().st_size==meta["rows"]*len(keys)*4
    grid=np.memmap(path,mode="r",dtype="<f4",shape=(len(CITIES),len(TIMES),3,len(keys)))
    # Recompute the NWP reference, including the membership changes.
    reference=np.nanmean(array("T").astype(float),axis=3)
    original=grid[...,keys.index("tree/mean")]
    np.testing.assert_allclose(original,reference,atol=1e-5,rtol=0,equal_nan=True)
    truth=array("obs")[...,0].astype(float)
    y=truth[...,None]-original
    sub=np.r_[0:END,TRIAL:len(TIMES)]
    tags=np.broadcast_to((sub>=TRIAL)[None,:,None],(14,len(sub),3)).ravel()
    city=np.broadcast_to(np.arange(14)[:,None,None],(14,len(sub),3)).ravel()
    week=np.broadcast_to((sub//168)[None,:,None],(14,len(sub),3)).ravel()
    target=y[:,sub].ravel()
    keep=np.isfinite(target)
    x=np.asarray(grid[:,sub]).reshape(len(tags),-1)
    assert not np.isinf(x).any()
    planted=inspect_column(target,tags,keep,target)
    assert planted['variance_removed']>99.9999
    ix=np.r_[rotation(TIMES[:END]),TRIAL+rotation(TIMES[TRIAL:])]
    rotated=inspect_column(y[:,ix].ravel(),tags,keep,target)
    assert rotated['variance_removed']<80.
    details={}
    for i,key in enumerate(keys):
        details[key]=inspect_column(x[:,i].astype(float),tags,keep,target)
    strongest=sorted(details,key=lambda k:-details[k]['variance_removed'])[:10]
    missing=sorted(details,key=lambda k:-abs(details[k]['missing_before']-details[k]['missing_after']))[:10]
    shift={g:drift(x,keys,tags,city,week,g) for g in ('city','week')}
    by_month={}
    for month in np.unique(TIMES.astype('datetime64[M]')):
        ids=TIMES.astype("datetime64[M]")==month
        t=array("T")[:,ids]
        by_month[str(month)]={"hours":int(ids.sum()),"label_coverage":float(np.isfinite(truth[:,ids]).mean()),
                               "model_coverage":np.isfinite(t).mean(axis=(0,1,2)),"spread":float(np.nanmean(np.nanstd(t,axis=3)))}
    payload=dict(source=sha(path),columns=details,positive_control=planted,negative_control=rotated,
                 strongest=strongest,missing=missing,shift=shift,by_month=by_month)
    dump(payload,"input-review")
    print("controls",planted["variance_removed"],rotated["variance_removed"])
    print("strongest",[(k,round(details[k]["variance_removed"],4)) for k in strongest[:5]])
    print("missing",[(k,round(details[k]["missing_after"]-details[k]["missing_before"],4)) for k in missing[:5]])
    print("shift",shift)
if __name__=="__main__":
    main()
