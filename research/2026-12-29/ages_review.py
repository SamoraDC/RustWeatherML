"""Read every saved adjustment. Reconstruct eligibility and historical losses independently."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from study import OUT, SCORE, TIMES, regions, short, array, arms, dump

def review(prune=False):
    code="prune" if prune else "ages"
    raw=np.loadtxt(OUT/f"{code}.csv",delimiter=",",skiprows=1,ndmin=2)
    assert raw.shape[1]==(8 if prune else 6)
    c,t,l=raw[:,:3].astype(int).T
    assert np.array_equal(np.stack([c,t,l],axis=1),raw[:,:3])
    first=1 if prune else 2
    shape=(14,len(TIMES)-SCORE,4-first)
    ids=(c,t,l-first)
    key=np.ravel_multi_index(ids,shape)
    base=arms()["new" if prune else "J1"][:,SCORE:,first-1:]
    e=array("obs")[:,SCORE:,0,None].astype(float)-base.astype(float)
    assert np.isfinite(raw).all()
    assert np.allclose(raw[:,3],e[ids],rtol=0,atol=2e-6)
    observed=np.isfinite(e)
    if prune:
        guidance=np.isfinite(array("T")[:,SCORE:]).any(-1)
        observed &= guidance
    assert np.array_equal(np.sort(key),np.flatnonzero(observed))
    arms_loss=[np.where(observed,np.abs(e),np.nan)]
    for shift in raw.T[4:]:
        b=np.full(shape,np.nan)
        b[ids]=np.abs(e[ids]-shift)
        arms_loss.append(b)
    results=dict(paired_including_tail=len(key))
    comparisons=(dict(full=(0,1),thin=(1,2),delay=(1,3),delay_thin=(3,4))
                 if prune else dict(ages=(0,1),control=(0,2)))
    for name,(a,b) in comparisons.items():
        x,y=arms_loss[a],arms_loss[b]
        r=regions(x,y)
        r["per_lead"]=[regions(x[...,i],y[...,i]) for i in range(shape[-1])]
        r["fortnight"]=regions(x,y,width=336)
        results[name]=r
        print(name,short(r),"by lead",[(short(h),round(h["all"]["p"],4)) for h in r["per_lead"]],flush=True)
    if prune:
        results["rule"]=all(results[n]["all"]["ci"][0]>=-.10 for n in ("thin","delay_thin"))
    else:
        hit,ctrl=[results[n]["per_lead"] for n in ("ages","control")]
        results["p_joint"]=max(r["all"]["p"] for r in hit)
        results["rule"]=all(r["all"]["gain"]>=.1 and p["all"]["gain"]<r["all"]["gain"]/3
                            for r,p in zip(hit,ctrl))
    dump(results,code)
    print("decision",results["rule"])

if __name__=="__main__":
    assert sys.argv[1:] in (["prune"],["ages"])
    review(sys.argv[1]=="prune")
