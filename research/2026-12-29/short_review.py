"""L6 and P35. Scoring is independent of the Rust fitter. Positive numbers mean lower loss."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json
import numpy as np
from study import OUT, SCORE, TIMES, regions, short, array, arms, dump, paired

HOURS=len(TIMES)-SCORE
NAMES=["none","five","physical","rotated","solar","extra","placebo"]


def review():
    raw=np.loadtxt(OUT/"short.csv",delimiter=",",skiprows=1,ndmin=2)
    assert raw.shape[1]==len(NAMES)+3
    c,i,k=raw[:,:3].astype(int).T
    assert np.array_equal(np.stack([c,i,k],axis=1),raw[:,:3])
    assert (c>=0).all() and (c<14).all() and (i>=0).all() and (i+k<HOURS).all()
    assert k.min()==1 and k.max()==6
    key=np.ravel_multi_index((c,i,k-1),(14,HOURS,6))
    assert len(set(key.tolist()))==len(key)
    e=array("obs")[:,:,0]-arms()["J1"][:,:,0]
    assert np.allclose(raw[:,3],e[c,SCORE+i+k],atol=1e-8,rtol=0)
    assert np.isfinite(e[c,SCORE+i-1]).all()
    # Rebuild eligibility from the unmodified observation feed. No loss-dependent pruning.
    valid=np.isfinite(e)
    expected=sum((valid[:,SCORE-1:-h-1]&valid[:,SCORE+h:]).sum() for h in range(1,7))
    assert expected==len(key)
    x={}
    for j,name in enumerate(NAMES):
        a=np.full((14,HOURS,6),np.nan)
        a[c,i,k-1]=abs(raw[:,3+j])
        x[name]=a
    result={"paired_including_tail":int(len(key)),"mixing_rows":int(np.isfinite(x["physical"]).sum()),
            "fitted":json.loads((OUT/"short-fit.json").read_text())["mixing"]}
    ids=np.array([i for i in range(14) if i!=8])
    for name in NAMES[1:]:
        a=x["none" if name=="five" else "five"]
        b=x[name]
        r=regions(a,b)
        r["per_hour"]=[regions(a[...,j],b[...,j],draws=0) for j in range(6)]
        r["without_oslo"]=paired(a[ids],b[ids])
        r["fortnight"]=regions(a,b,width=336)
        r["all_days_mae"]=[np.nanmean(np.nanmean(np.where(np.isfinite(b),z,np.nan),axis=(1,2))) for z in (a,b)]
        print(name,short(r),r["all"]["p"],"without Oslo",round(r["without_oslo"]["gain"],3),flush=True)
        result[name]=r
    def gain(name):
        return result[name]["all"]["gain"]
    p=result["physical"]
    result["P35"]=dict(threshold=gain("physical")>=.5,ci=p["all"]["ci"][0]>0,brazil=p["br"]["gain"]>=0,
        solar=gain("solar")<gain("physical")/3,weather=gain("rotated")<gain("physical")/3)
    result["L6"]=dict(threshold=gain("extra")>=.5,placebo=gain("placebo")<=0,
                      brazil=result["extra"]["br"]["gain"]>=0)
    dump(result,"short")
    print("P35",result["P35"],"L6",result["L6"],"alpha",result["fitted"])


if __name__=="__main__":
    review()
