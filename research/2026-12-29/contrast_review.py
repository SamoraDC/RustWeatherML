"""Blind to reserved periods. Adversarial, paired review of the single H37 exercise."""
import csv
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json
import numpy as np
from scipy.special import ndtr
from study import OUT, CITIES, TIMES, TRIAL, dump, regions, paired, short, array, arms, sha

CALENDAR = np.r_[np.arange(212*24,232*24),np.arange(TRIAL,365*24)]
CAL_END = 20*24
BASE = "j1"
MAIN = "primary"
AUX = ["raw","offset","unprotected","temperature","standalone","target_null","rh_null","held"]
DROP = ["drop"+str(i) for i in range(7)]
COLUMNS = [BASE, MAIN, *AUX, *DROP]
DIR = OUT / "h37"


def read():
    expected = ["city","hour","lead","truth",BASE,"raw","offset",MAIN,"unprotected","temperature",
                "standalone","target_null","rh_null","held","c_low","c_high","n",*DROP]
    n = len(CALENDAR)
    data = np.empty((14,n,3,len(expected)-3), np.float64)
    times = np.datetime_as_string(TIMES[CALENDAR],unit="h").tolist()
    digests = {}
    for lead in range(3):
        path = DIR/f"lead{lead+1}-rows.csv"
        digests[path.name] = sha(path)
        with path.open() as f:
            rows=csv.reader(f)
            assert next(rows)==expected
            for c,city in enumerate(CITIES):
                for t,hour in enumerate(times):
                    r=next(rows)
                    if r[:3]!=[city,hour,str(lead+1)] or len(r)!=len(expected):
                        raise ValueError(f"row mismatch {city}, {hour}, lead {lead+1}")
                    data[c,t,lead] = r[3:]
            assert next(rows,None) is None
    d = {k:data[...,i] for i,k in enumerate(expected[3:])}
    assert all(np.isfinite(d[k]).all() for k in expected[4:])
    assert np.array_equal(d[BASE],arms()["J1"][:,CALENDAR,:])
    y=array("obs")[:,CALENDAR,0,None]
    assert np.array_equal(np.broadcast_to(y,d["truth"].shape),d["truth"],equal_nan=True)
    return d,digests


def summarize(d):
    return d.mean(axis=0).tolist() if d.ndim==1 else np.nanmean(np.nanmean(d,axis=tuple(range(1,d.ndim))))


def metrics(diff,reference=None):
    fit=diff[:,:CAL_END]
    score=diff[:,CAL_END:]
    mag=np.abs(score)
    sigma=np.nanmean(np.abs(fit),axis=(0,1))*np.sqrt(np.pi/2)
    intervals=np.nanquantile(np.abs(fit),[.8,.95],axis=(0,1),method="inverted_cdf")
    assert np.isfinite(sigma).all() and (sigma>0).all()
    assert (intervals[1]>=intervals[0]).all()
    if reference:
        for i in range(3):
            record=json.loads((DIR/f"lead{i+1}-bands.json").read_text())
            assert np.allclose(intervals[:,i],record["radii"],atol=1e-9,rtol=0)
            assert abs(sigma[i]-record["sigma"])<1e-9
    z = score/sigma
    gaussian=sigma*(z*(2*ndtr(z)-1)+np.sqrt(2/np.pi)*np.exp(-0.5*z**2)-1/np.sqrt(np.pi))
    means=lambda x: np.nanmean(x,axis=(1,2))
    def indicator(condition):
        return np.where(np.isfinite(score),condition.astype(float),np.nan)
    losses = {"mae":mag,"crps":gaussian,"mse":score**2}
    stats = dict(mae=summarize(mag),rmse=np.sqrt(means(score**2)).mean(),bias=summarize(score),
                 hit05=summarize(indicator(mag<=.5)),hit1=summarize(indicator(mag<=1)),
                 q95=np.nanquantile(mag,.95,axis=(1,2)).mean(),crps=summarize(gaussian),
                 sigma=sigma,mae_city=means(mag),mae_lead=np.nanmean(np.nanmean(mag,1),0))
    for p,r in zip([80,95],intervals):
        name=f"is{p}"
        losses[name]=2*r+2*np.maximum(0.,mag-r)/(1-p/100)
        stats[name]=summarize(losses[name])
        stats[f"cov{p}"]=summarize(indicator(mag<=r))
        stats[f"cov{p}_lead"]=np.nanmean(np.nanmean(indicator(mag<=r),1),0)
        stats[f"width{p}"]=r*2
    return stats,losses


def analyze():
    d,digests=read()
    truth=d["truth"]
    results=dict(input_hashes=digests,calibration_hours=CAL_END,scored_hours=truth.shape[1]-CAL_END,
                 regression={},comparisons={})
    base_loss=None
    for name in COLUMNS:
        m,loss=metrics(d[name]-truth,name==MAIN)
        results["regression"][name]=m
        if name==BASE:
            base_loss=loss
            continue
        gain=regions(base_loss["mae"],loss["mae"])
        results["comparisons"][name]=gain
        print(name,short(gain),flush=True)
        if name==MAIN:
            res={k:regions(base_loss[k],x) for k,x in loss.items() if k!="mae"}
            gain["other_losses"]=res
            gain["leads"]=[regions(base_loss["mae"][...,i],loss["mae"][...,i]) for i in range(3)]
            native=np.arange(126*24)%6==0
            for key,keep in (("native",native),("between",~native)):
                mask=keep[None,:,None]
                gain[key]=regions(np.where(mask,base_loss["mae"],np.nan),np.where(mask,loss["mae"],np.nan))
            gain["fortnight"]=regions(base_loss["mae"],loss["mae"],width=336)
            gain["vs_temperature"]=regions(np.abs(d["temperature"]-truth)[:,CAL_END:],loss["mae"])
            gain["vs_unprotected"]=regions(np.abs(d["unprotected"]-truth)[:,CAL_END:],loss["mae"])
    # On exactly the same verification rows, how far from a direct replacement?
    old=arms()
    for ref in ("v3","J3","J1"):
        past=abs(old[ref][:,TRIAL:].astype(float)-truth[:,CAL_END:])
        for name in (MAIN,"standalone"):
            result=regions(past,np.abs(d[name]-truth)[:,CAL_END:])
            results[f"{name}_vs_{ref}"]=result
    y=truth[:,CAL_END:]
    e=y-d[BASE][:,CAL_END:]
    ok=np.isfinite(e)
    c=(d[MAIN]-d[BASE])[:,CAL_END:]
    low=d["c_low"][:,CAL_END:]
    high=d["c_high"][:,CAL_END:]
    assert np.max(abs(c))<=1+1e-10
    assert np.allclose(c,np.clip(np.clip(0.,low,high),-1,1),rtol=0,atol=1e-11)
    inside=ok&(low<=e)&(e<=high)
    delta=np.maximum(0.,np.maximum(low-e,e-high))
    lhs=(e-c)**2+c**2-e**2-2*np.abs(c)*delta
    assert np.nanmax(lhs)<=1e-9
    assert np.all(np.abs(e[inside]-c[inside])<=np.abs(e[inside])+1e-9)
    sign_violations=0
    for k in DROP:
        sign_violations+=np.count_nonzero(c*(d[k]-d[BASE])[:,CAL_END:]<-1e-10)
    assert sign_violations==0
    selected=ok&(np.abs(c)>1e-12)
    assert selected.any()
    worse=np.abs(e-c)>np.abs(e)+1e-10
    results["mechanism"]=dict(eligible=int(ok.sum()),applied=int(selected.sum()),
        insufficient=int((ok&(d["n"][:,CAL_END:]<4)).sum()),bracketed=int(inside.sum()),
        rate_inside=inside.sum()/ok.sum(),worse_fraction_when_applied=worse[selected].mean(),
        sign_changes_on_deletion=sign_violations,
        max_bound_violation=float(np.nanmax(lhs)),mae_shift=np.mean(abs(c[ok])),
        applied_quantiles=np.quantile(np.abs(c[selected]),[.25,.5,.95,.99,1]),
        misbracketing_quantiles=np.quantile(delta[ok],[.5,.9,.99]))
    comparison=results["comparisons"]
    main=comparison[MAIN]
    r=main["all"]
    metrics_all=results["regression"]
    oldm,newm=metrics_all[BASE],metrics_all[MAIN]
    checks=dict(gain=r["gain"]>=.50,ci=r["ci"][0]>0 and r["bootstrap"][0]>0,
        p=r["p"]<.005, cities=r["better_cities"]>=10, weeks=r["better_weeks"]>=12,
        brazil=main["br"]["gain"]>=0,native=main["native"]["all"]["gain"]>=0,
        no_lead_loss=all(t["all"]["gain"]>=0 for t in main["leads"]),
        moisture=main["vs_temperature"]["all"]["gain"]>0,
        rotation=comparison["rh_null"]["all"]["gain"]<r["gain"]/3,
        shuffled_target=comparison["target_null"]["all"]["gain"]<=0,
        rmse=newm["rmse"]<=oldm["rmse"],hit1=newm["hit1"]>=oldm["hit1"],
        crps=newm["crps"]<=oldm["crps"],
        intervals=all(main["other_losses"][f"is{p}"]["all"]["gain"]>=-.5 for p in (80,95)),
        calibrated=all(abs(newm[f"cov{p}"]-p/100)<=.03 for p in (80,95)),
        deletion=min(comparison[k]["all"]["gain"] for k in DROP)>=-.5)
    results["screen"]=dict(passed=all(checks.values()),criteria=checks,
                          failed=[k for k,v in checks.items() if not v],operational_eligibility=False)
    print("H37",results["screen"],flush=True)
    print("Pooled details (same city weights)",results["mechanism"],flush=True)
    dump(results,"contrast")


if __name__=="__main__":
    analyze()
