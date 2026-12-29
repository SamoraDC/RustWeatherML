"""Reject, accept a screen, or report an inconclusive descriptive transport.
Every prediction is re-computed from a verified fit before any scoring.
"""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from study import array,arms,OUT,TIMES,CITIES,TRIAL,dump,paired,regions,sha,META
from spreads import forecasts
from measure import metrics,reliability,pair_details,normal_losses,worst_days
from screens_review import holm,screen_values
from regional_review import cluster
from revision_check import (ROOT,POOL,STATIONS,CELLS,PSTART,PTEST,ACTUAL,MODES,describe,predict,model,
                            city_rows,cities,rot)

def read(name,sites,start,n,arms):
    path=ROOT/(name+".csv")
    with path.open() as file:header=file.readline().strip().split(",")
    assert header==["station","cell","hour","lead","truth","active"]+[s+v for s in arms for v in ("","_sd","_crps")]
    station=np.loadtxt(path,dtype=str,delimiter=',',skiprows=1,usecols=0)
    assert station.size==3*len(sites)*n
    assert np.array_equal(station,np.tile(np.repeat([x[0] for x in sites],n),3))
    records=np.loadtxt(path,delimiter=',',skiprows=1,usecols=range(1,len(header)))
    assert not np.isinf(records).any()
    records=records.reshape(3,len(sites),n,-1).transpose(1,2,0,3)
    result={key:records[...,j] for j,key in enumerate(header[1:])}
    assert (result["cell"]==np.array([x[1] for x in sites])[:,None,None]).all()
    assert (result["hour"]==np.arange(start,start+n)[None,:,None]).all()
    assert (result["lead"]==np.arange(1,4)).all()
    assert np.isin(result["active"],[0,1]).all()
    return result

def verify(dct,i,k,expect):
    worst=0.
    for key,value in expect.items():
        target=dct[key][i,:,k]
        np.testing.assert_allclose(target,value,rtol=0,atol=2e-6,equal_nan=True,err_msg=f"{key} at station {i}, lead {k+1}")
        if np.isfinite(value).any():worst=max(worst,float(np.nanmax(abs(target-value))))
    return worst

def base(f,fit):
    a,b,c,d=predict(f,fit)
    z=f['valid']
    return dict(raw=np.where(z,f["mean"],np.nan),raw_sd=np.where(z,f["scale"],np.nan),
                current=np.where(z,a,np.nan),current_sd=np.where(z,b,np.nan),
                standalone=np.where(z,a+c,np.nan),standalone_sd=np.where(z,b*d,np.nan),
                active=z*1.,truth=f['y'])

def scores(dct,names,y,ref):
    out={}
    errors={}
    for name in names:
        m,s=dct[name],dct[name+"_sd"]
        assert np.all((np.isfinite(m)==np.isfinite(s))) and np.all(s[np.isfinite(s)]>0.)
        z=normal_losses(m,s,y,ref)
        rust=dct[name+"_crps"]
        np.testing.assert_allclose(rust,z["crps"],atol=8e-6,rtol=0,equal_nan=True)
        errors[name]=float(np.nanmax(abs(rust-z["crps"])))
        out[name]=z
    return out,errors

def spatial():
    ids=np.flatnonzero(CELLS%5==0)
    n=25*168
    t=np.arange(PTEST,PTEST+n)
    names=["base","current","full"]
    a=read("spatial",[(STATIONS[i]['name'],CELLS[i]) for i in ids],PSTART+PTEST,n,names)
    worst=0.
    for k in range(3):
        params=model(k+1,"spatial")
        for j,i in enumerate(ids):
            f=describe(POOL[i],t,PSTART,STATIONS[i]['lon'],k+1)
            expected=base(f,params)
            ren={"raw":"base","raw_sd":"base_sd","standalone":"full","standalone_sd":"full_sd"}
            worst=max(worst,verify(a,j,k,{ren.get(s,s):v for s,v in expected.items()}))
    y=a['truth']
    losses,errors=scores(a,names,y,a['current'])
    def weeks(name,loss):
        return np.nansum(losses[name][loss].reshape(len(ids),25,-1),axis=2)
    comp={label:{l:cluster(weeks(label,l),weeks('full',l),CELLS[ids]) for l in ("mae","crps")} for label in names[:2]}
    outputs={name:metrics(a[name],y,a[name+"_sd"]) for name in names}
    mask=np.isfinite(y+a["full"])
    observations=mask.sum((1,2))
    return dict(inputs=sha(ROOT/"spatial.csv"),usable=dict(zip((STATIONS[i]['name'] for i in ids),observations)),
                scores=comp,performance=outputs,pairs=int(mask.sum()),crps_error=errors,largest_error=worst)

def cities_test():
    t=TIMES[TRIAL:]
    n=len(t)
    names=["anchor","raw","current","standalone",*ACTUAL]
    a=read("cities",[(name,i+10000) for i,name in enumerate(CITIES)],int(t[0].astype(int)),n,names)
    indices=np.arange(META['n']-n,META['n'])
    truth=array('obs')[:,TRIAL:,0].astype(float)
    y=np.broadcast_to(truth[...,None],(*truth.shape,3))
    j1=arms()["J1"][:,TRIAL:].astype("<f4").astype(float)
    sd=forecasts()[2][:,TRIAL:].astype("<f4").astype(float)
    np.testing.assert_array_equal(a["truth"],y)
    np.testing.assert_array_equal(a['anchor'],j1)
    np.testing.assert_array_equal(a['anchor_sd'],sd)
    shift=rot(t.astype(int),np.ones(n,bool))
    worst=0.
    for i,(_,_,lon,_) in enumerate(cities()):
        row=city_rows(i)
        for k in range(3):
            v=describe(row,indices,META['i0'],lon,k+1)
            omit=describe(row,indices,META['i0'],lon,k+1,True)
            e=base(v,model(k+1,"full"))
            for name in ACTUAL:
                ref="full" if name=="rotate" else name
                f=omit if name=="without_first" else v
                _,_,movement,multiplier=predict(f,model(k+1,ref))
                if name=="rotate":
                    movement=movement[shift];multiplier=multiplier[shift]
                assert np.max(abs(movement))<=1. and np.min(multiplier)>=.75 and np.max(multiplier)<=1.25
                e[name]=j1[i,:,k]+np.where(v["valid"],movement,0.)
                e[name+"_sd"]=sd[i,:,k]*np.where(v["valid"],multiplier,1.)
            worst=max(worst,verify(a,i,k,e))
    losses,err=scores(a,names,y,j1)
    ok=np.isfinite(y+j1+sd)
    active=ok & (a["active"]>0)
    assert np.isfinite(a['full']+a['full_sd']).all()
    perf={s:metrics(a[s],y,a[s+"_sd"],ok) for s in names}
    main={key:pair_details(losses["anchor"][key],losses["full"][key],t) for key in ("mae","crps","decision")}
    controls={name:{key:regions(losses["anchor"][key],losses[name][key])
              for key in ("mae","crps")} for name in ACTUAL[1:]}
    alt={name:{key:paired(losses[name][key],losses["standalone"][key])
            for key in ("mae","crps")} for name in ("raw","current","anchor")}
    ablation={key:paired(losses["no_penalty"][key],losses['full'][key]) for key in ("mae","crps")}
    complete={key:paired(np.where(active,losses["anchor"][key],np.nan),np.where(active,losses["full"][key],np.nan))
              for key in ("mae","crps")}
    reliability_table={s:reliability(a[s],a[s+"_sd"],y,j1,ok) for s in ("anchor","full")}
    size=np.abs(a['full']-j1)
    checks=dict()
    p0=screen_values()
    p0["H41"]=json.loads((OUT/"bridge.json").read_text())["holm_sensitivity"]["H41"]["p"]
    p0["H45"]=max(main[x]["all"]["p"] for x in ("mae","crps"))
    corrected=holm(p0)
    for loss in ("mae","crps"):
        v=main[loss];r=v["all"]
        passed={"minimum":r["gain"]>=.50,"interval":min(r["ci"][0],r["bootstrap"][0])>0,
                "p":r['p']<.005,"cities":r["better_cities"]>=10,"weeks":r["better_weeks"]>=12,
                "br":v["br"]["gain"]>=0,"horizons":min(x["all"]["gain"] for x in v["leads"])>=0,
                "native":v["native"]["all"]["gain"]>0,"complete":complete[loss]["gain"]>0}
        for name in ("rotate","null"):passed[name]=controls[name][loss]["all"]["gain"]<r["gain"]/3
        for name in ("without_tffr","new_cells"):passed[name]=controls[name][loss]["all"]["gain"]>0
        checks.update({loss+"_"+k:bool(v) for k,v in passed.items()})
    a0,b0=perf["anchor"],perf["full"]
    checks.update(rmse=bool(b0['rmse']<=a0['rmse']),hits=b0["within_one"]>=a0["within_one"],
                  coverage=abs(b0["p80"]["coverage"]-.8)<=abs(a0["p80"]["coverage"]-.8),
                  family=bool(corrected["H45"]["adjusted"]<.05))
    return dict(inputs=sha(ROOT/"cities.csv"),rows=y.size,pairs=int(ok.sum()),active=int(active.sum()),
                largest_error=worst,crps_error=err,mean_step=float(size[ok].mean()),
                clipped=float(np.mean(size[ok]>=1.-1e-12)),performance=perf,main=main,controls=controls,
                standalone=alt,penalty_over_unprotected=ablation,complete=complete,reliability=reliability_table,
                worst_days=worst_days(a["full"],j1,y,t),holm=corrected,checks=checks,passes=all(checks.values()))

def main():
    for d in range(1,4):
        review=json.loads((ROOT/f"verification-{d}.json").read_text())
        assert set(review)==set(MODES)
        for name,row in review.items():assert row["fingerprint"]==sha(ROOT/"fits"/f"{name}-{d}.bin")
    space=spatial()
    actual=cities_test()
    transfer_ok=all(z["gain"]>=0 for z in space["scores"]["current"].values())
    dump(dict(spatial=space,cities=actual,geographic_veto=not transfer_ok),"revision")
    for key in ("mae","crps","decision"):
        v=actual["main"][key]
        print(key,v["all"]["gain"],v["all"]["ci"],v["br"]["gain"],[x["all"]["gain"] for x in v["leads"]])
    print("fails",[k for k,v in actual["checks"].items() if not v])
    print("space",space["pairs"],{k:v["gain"] for k,v in space["scores"]["current"].items()})
if __name__=="__main__":main()
