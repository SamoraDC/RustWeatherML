"""Independent verifier for Amendment 41. Reconstruct truth, eligibility, scales and reference
point errors from files written before any bridge was fitted. No scorer returns a new forecast.
"""
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from scipy.special import ndtr,ndtri
from study import OUT, SCORE, TIMES, array, arms, paired, regions, dump, short, CITIES
from screens_review import screen_values, holm
from spreads import forecasts

BASE=OUT/"bridge"
WINDOW=len(TIMES)-SCORE
FULL=WINDOW//168*168
assert FULL==17*168
NAMES=["anchor","base","full","no_phase","rotate","null"]
SCALE=["s0","sbase","sfull","sno_phase","srotate","snull"]


def read(filename,lag):
    f=BASE/filename
    with f.open() as stream:
        names=stream.readline().strip().split(",")
    assert len(names)==len(set(names))
    rows=np.loadtxt(f,delimiter=",",skiprows=1)
    assert rows.shape[1]==len(names) and np.isfinite(rows).all()
    a,i,h=rows[:,:3].astype(int).T
    assert np.array_equal(np.stack([a,i,h],1),rows[:,:3])
    count=7-lag
    shape=(14,WINDOW,count)
    key=(a,i,h-1)
    z=np.ravel_multi_index(key,shape)
    assert len(np.unique(z))==len(z)
    y=array("obs")[:,:,0]
    valid=np.isfinite(y)
    mask=np.zeros(shape,bool)
    for k in range(1,count+1):
        mask[:,:-k,k-1]=valid[:,SCORE-lag:-lag-k]&valid[:,SCORE+k:]
    assert np.array_equal(np.sort(z),np.flatnonzero(mask))
    assert np.array_equal(rows[:,names.index("truth")],y[a,SCORE+i+h])
    if lag==1:
        p=arms()["J1"][:,:,0]
        s=forecasts()[2][:,:,0]
        assert np.array_equal(rows[:,names.index("anchor")],p[a,SCORE+i+h])
        assert np.array_equal(rows[:,names.index("s0")],s[a,SCORE+i+h])
        old=np.loadtxt(OUT/"short.csv",delimiter=",",skiprows=1,usecols=[0,1,2,4])
        lookup=np.full(shape,np.nan)
        city,issue,horizon=old[:,:3].astype(int).T
        lookup[city,issue,horizon-1]=old[:,3]
        error=rows[:,names.index("truth")]-rows[:,names.index("base")]
        assert np.allclose(error,lookup[key],atol=2e-6,rtol=0)
        left=np.asarray(json.loads((OUT/"short-fit.json").read_text())["five"]["left"],np.float32)
        assert np.allclose(rows[:,names.index("sbase")],s[a,SCORE+i+h].astype(float)*left[h],atol=1e-8,rtol=0)
        assert np.all(np.abs(rows[:,names.index("delay")])<=2.)
        assert np.all((rows[:,names.index("reliability")]>=0)&(rows[:,names.index("reliability")]<=1))
    data={}
    for j,name in enumerate(names[3:],3):
        v=np.full(shape,np.nan)
        v[key]=rows[:,j]
        data[name]=v
    return data,mask


def normal(m,s,y,anchor=None):
    e=m-y
    ok=np.isfinite(y)
    assert np.all(s[ok]>0.) and np.isfinite((m+s)[ok]).all()
    z=e/s
    crps=e*(2*ndtr(z)-1)+s*(np.sqrt(2/np.pi)*np.exp(-.5*z*z)-1/np.sqrt(np.pi))
    out=dict(mae=np.abs(e),crps=crps)
    if anchor is not None:
        low=ndtr((anchor-1-m)/s)
        high=ndtr((m-anchor-1)/s)
        out["decision"]=crps+.5*((low-(y<anchor-1))**2+(high-(y>anchor+1))**2)
    return out


def describe(m,s,y,mask):
    keep=mask[:,:FULL]
    def avg(a):
        values=np.nanmean(np.where(keep,a[:,:FULL],np.nan),axis=(1,2))
        return np.mean(values)
    e=m-y
    result=dict(bias=avg(e),rmse=np.mean(np.sqrt(np.nanmean(e[:,:FULL]**2,axis=(1,2)))),
                hit_half=avg(np.abs(e)<=.5),hit_one=avg(np.abs(e)<=1.),mae=avg(abs(e)),
                p95=np.nanquantile(abs(e[:,:FULL]),.95),retained=int(keep.sum()),available=int(mask.sum()))
    for key,alpha in [("80",.2),("95",.05)]:
        half=s*ndtri(1-alpha/2)
        result["interval"+key]=dict(coverage=avg(np.abs(e)<=half),width=avg(2*half),
                                       loss=avg(2*half+2/alpha*np.maximum(0.,np.abs(e)-half)))
    return result


def compare(a,b):
    y=regions(a,b)
    y["per_horizon"]=[regions(a[...,k],b[...,k],draws=0) for k in range(a.shape[2])]
    y["longer_blocks"]=regions(a,b,width=336)
    no_oslo=np.arange(14)!=CITIES.index("oslo")
    y["without_oslo"]=paired(a[no_oslo],b[no_oslo])
    y["full_window_means"]=[np.nanmean(np.nanmean(q,axis=(1,2))) for q in (a,b)]
    return y


def run():
    d,mask=read("predictions.csv",1)
    lagged,late_mask=read("lagged.csv",2)
    y=d["truth"]
    assert np.nanmax(abs(d["full"]-d["anchor"]))<=6+1e-10
    factors=d["sfull"]/np.clip(d["s0"],.25,4.)
    assert np.nanmin(factors)>=.15-1e-10 and np.nanmax(factors)<=1.85+1e-10
    trial={}
    for name,sd in zip(NAMES,SCALE):
        trial[name]=normal(d[name],d[sd],y,d["anchor"])
    checks={k:np.nanmax(abs(trial["full"][k]-d[k])) for k in ["crps","decision"]}
    assert max(checks.values())<1.2e-5
    summary={key:describe(d[key],d[sd],y,mask) for key,sd in zip(NAMES,SCALE)}
    results=dict(metrics=summary,score_discrepancy=checks,
                 clamp_fraction=np.nanmean(d["clamped"]),extrapolated_fraction=np.nanmean(d["extrapolated"]),
                 absolute_delay=np.nanquantile(abs(d["delay"]),[.5,.95,.99]),reliability=np.nanquantile(d["reliability"],[.05,.5,.95]))
    print("baseline",summary["base"],"candidate",summary["full"],flush=True)
    comparisons={}
    for ref,alt in [("base","full"),("anchor","full"),("no_phase","full"),("rotate","full"),("base","null"),
                    ("base","no_phase"),("base","rotate")]:
        name=alt+"_vs_"+ref
        contrasts={k:compare(trial[ref][k],trial[alt][k]) for k in trial[ref]}
        comparisons[name]=contrasts
        print(name," ".join(f"{k} {short(v)}" for k,v in contrasts.items()),flush=True)
    latest=normal(lagged["full"],lagged["sfull"],lagged["truth"])
    previous=normal(lagged["base"],lagged["sbase"],lagged["truth"])
    comparisons["late"]={k:compare(previous[k],latest[k]) for k in latest}
    print("late"," ".join(k+" "+short(v) for k,v in comparisons["late"].items()))
    results["lagged_available"]=int(late_mask.sum())
    results["comparisons"]=comparisons
    stress={}
    for label in ("delete","spike","half","double"):
        values=normal(d[label],d[label+"_sd"],y,d["anchor"])
        delta=abs(d[label]-d["full"])
        m=d["base_"+label] if label in ("delete","spike") else d["base"]
        s=d["sbase"]*dict(half=.5,double=2.).get(label,1.)
        other=normal(m,s,y,d["anchor"])
        stress[label]={"candidate_change":np.nanquantile(delta,[.5,.95,1]),
                       "base_change":np.nanquantile(abs(m-d["base"]),[.5,.95,1]),
                       "loss_against_perturbed_base":{k:regions(other[k],values[k]) for k in ["mae","crps"]}}
    results["stress"]=stress
    solar=np.array([[np.nanmean(np.where(d["solar"][:,:FULL]==h,trial[name]["mae"][:,:FULL],np.nan)) for h in range(24)]
                    for name in ("base","full")])
    indices=np.argsort(solar[0])[-6:][::-1]
    results["largest_solar"]=dict(hour=indices,mae=solar[:,indices])
    tests={}
    for k in ["mae","crps"]:
        v=comparisons["full_vs_base"][k]
        a=v["all"]
        tests[k]=dict(threshold=a["gain"]>=.5,lower=a["ci"][0]>0,br=v["br"]["gain"]>=0,
                      stations=a["better_cities"]*3>=2*a["cities"],weeks=a["better_weeks"]*3>=2*a["weeks"],
                      ablation=comparisons["full_vs_no_phase"][k]["all"]["gain"]>0,
                      rotating=comparisons["full_vs_rotate"][k]["all"]["gain"]>0,
                      null=comparisons["null_vs_base"][k]["all"]["gain"]<=0,
                      lag=comparisons["late"][k]["all"]["gain"]>=0)
    a,b=summary["base"],summary["full"]
    tests["secondary"]=dict(rmse=b["rmse"]<=a["rmse"],accuracy=b["hit_one"]>=a["hit_one"],
                          coverage=abs(b["interval80"]["coverage"]-.8)<=abs(a["interval80"]["coverage"]-.8))
    joint=max(comparisons["full_vs_base"][k]["all"]["p"] for k in ("mae","crps"))
    results["holm_sensitivity"]=holm({**screen_values(),"H41":joint})
    results["decision"]=tests
    results["passes"]=all(all(v.values()) for v in tests.values())
    print("decision",json.dumps(tests,default=bool),"joint",joint,"pass",results["passes"])
    dump(results,"bridge")


if __name__=="__main__":
    run()
