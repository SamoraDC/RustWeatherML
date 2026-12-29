"""Decompose changes in verification scores. All comparisons are diagnostics.
Never train or select a correction with the data read by this module.
"""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import CITIES,TIMES,TRIAL,OUT,dump,sha,paired
from measure import avg,normal_losses
from regional_review import cluster
from revision_check import ROOT,STATIONS,CELLS,PTEST,PSTART
from revision_review import read

def inputs():
    names=["anchor","raw","current","standalone","full","rotate","null","without_tffr",
           "new_cells","without_first","no_penalty"]
    meta=json.loads((OUT/"revision.json").read_text())
    assert meta["cities"]["inputs"]==sha(ROOT/"cities.csv")
    return read("cities",[(name,i+10000) for i,name in enumerate(CITIES)],
                int(TIMES[TRIAL].astype(int)),len(TIMES)-TRIAL,names)

def decompose(a,anchor=None,scale=None):
    s,y=a['current'],a['truth']
    b=a['anchor'] if anchor is None else anchor
    sd=a['anchor_sd'] if scale is None else scale
    delta=a['full']-a['anchor']
    factor=a['full_sd']/a['anchor_sd']
    mask=(a['active']==1)&np.isfinite(y+s+b+sd+delta+factor)
    np.testing.assert_allclose(a['standalone'][mask]-s[mask],delta[mask],rtol=0,atol=3e-14)
    after=b+delta
    on_s=(y-s)**2-(y-a['standalone'])**2
    cost=2*delta*(b-s)
    on_b=(y-b)**2-(y-after)**2
    error=float(np.max(abs(on_b-on_s+cost)[mask]))
    assert error<1e-11
    def components(live):
        def mean(q):return float(avg(q,live).mean())
        u=mean(on_s);v=mean(cost);w=mean(on_b)
        assert abs(w-(u-v))<1e-12
        return dict(within=u,cross=v,result=w,step_rms=np.sqrt(mean(delta**2)),
                    anchor_rms=np.sqrt(mean((b-s)**2)),same_sign=mean(delta*(b-s)>0),n=live.sum())
    n=len(TIMES)-TRIAL
    lead=np.arange(3)
    city=np.arange(len(CITIES))[:,None,None]
    week=(np.arange(n)//168)[None,:,None]
    within=components(mask)
    by_lead=[components(mask&(lead==k)) for k in range(3)]
    by_city={s:components(mask&(city==i)) for i,s in enumerate(CITIES)}
    by_week=[components(mask&(week==w)) for w in range(18)]
    assert all(sum(v["n"] for v in cases)==mask.sum() for cases in [by_lead,by_week,by_city.values()])
    def crps(m,sigma):return np.where(mask,normal_losses(m,sigma,y,b)["crps"],np.nan)
    initial=crps(b,sd)
    alternatives=dict(location=crps(after,sd),scale=crps(b,sd*factor),joint=crps(after,sd*factor))
    checks={name:paired(initial,z) for name,z in alternatives.items()}
    return dict(squared=within,by_lead=by_lead,by_station=by_city,by_week=by_week,
                identity_error=error,crps=checks)

def sensitivity():
    meta=json.loads((OUT/"revision.json").read_text())
    assert meta["spatial"]["inputs"]==sha(ROOT/"spatial.csv")
    ids=np.flatnonzero(CELLS%5==0)
    a=read("spatial",[(STATIONS[i]['name'],CELLS[i]) for i in ids],PSTART+PTEST,25*168,
            ["base","current","full"])
    y=a["truth"]
    scores={n:normal_losses(a[n],a[n+"_sd"],y,a["current"]) for n in ("current","full")}
    def weeks(n,k):
        return np.nansum(scores[n][k].reshape(len(ids),25,-1),axis=2)
    checks={}
    for j,i in enumerate(ids):
        use=np.arange(len(ids))!=j
        checks[STATIONS[i]['name']]={k:cluster(weeks("current",k)[use],weeks("full",k)[use],
                                              CELLS[ids][use]) for k in ("mae","crps")}
    return checks

if __name__=="__main__":
    check=decompose(inputs())
    check["spatial_without"]=sensitivity()
    dump(check,"transport-audit")
    print("squared",check["squared"])
    print("crps",[(name,v["gain"]) for name,v in check["crps"].items()])
    print("no AYMO",[(k,v["gain"],v["ci"]) for k,v in check["spatial_without"]["AYMO"].items()])
