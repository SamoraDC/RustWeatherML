"""Open diagnostic only, Amendments 35/36/42/46. This code never picks a candidate."""
from pathlib import Path
import json,gzip,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import CITIES,OUT,TRIAL,array,arms,dump,paired,regions,sha,TIMES
from native_tables import TEST,HERE,FIELDS,SEEDS,TRAIN,ORDER,panel,regular,hourly_card,calendar
from measure import metrics,normal_losses,pair_details,reliability,worst_days
from transport_audit import decompose,inputs
from instrument import summarize

REGIONS=dict(all=slice(None),br=slice(None,4),other=slice(4,None))

def compare_panel(native,raw,y,school,root=OUT):
    actual=json.loads((root/"paired-trial.json").read_text())
    assert actual["weeks"]==18 and actual["tail"]==0
    forecasts={k:v.astype(float) for k,v in raw.items()}
    valid=np.isfinite(y)&np.logical_and.reduce([np.isfinite(x) for x in forecasts.values()])
    missing={k:int(np.isnan(v).sum()) for k,v in {"truth":y,**forecasts}.items()}
    assert list(missing.values())==actual["missing"]
    losses={k:np.where(valid,abs(v-y),np.nan) for k,v in forecasts.items()}
    diff=[]
    scores={}
    for name,m in forecasts.items():
        by={}
        for region,ids in REGIONS.items():
            rows=[]
            for lead in range(4):
                ix=(ids,slice(None)) if lead==0 else (ids,slice(None),lead-1)
                rust=actual[name][region][lead]
                q=metrics(m[ix],y[ix],mask=valid[ix])
                stats=paired(losses["v3"][ix],losses[name][ix])
                check={**{k:q[k] for k in ("bias","rmse","within_one")},
                       **{k:stats[k] for k in ("gain","se","kept","mean_b","by_city","by_week")}}
                assert set(check)==set(rust)
                for k,v in check.items():
                    error=float(np.max(abs(np.array(rust[k])-v)))
                    assert error<1e-10,(name,region,lead,k,error)
                    diff.append(error)
                rows.append(dict(scores=q,delta=stats))
            by[region]=rows
        scores[name]=by
    controls={}
    for source,new in [("v3","published"),("J1","published"),("trees","published"),
                       ("J3","own"),("J1","own"),("own","published")]:
        controls[source+"__"+new]=pair_details(losses[source],losses[new],TEST)
    errorcor={}
    for i,k in enumerate(ORDER):
        for l in ORDER[i+1:]:
            def corr(valid):
                return float(np.corrcoef((forecasts[k]-y)[valid],(forecasts[l]-y)[valid])[0,1])
            errorcor[k+"__"+l]=[corr(valid & (np.arange(3)==j)) for j in range(3)]
    primary=controls["v3__published"]["all"]
    assert primary["kept"]==valid.sum()
    bar=bool(primary["gain"]>=.50 and primary["better_cities"]>=10 and primary["better_weeks"]>=12
             and min(primary["ci"][0],primary["bootstrap"][0])>0.)
    raw_pairs={k:metrics(v,y) for k,v in forecasts.items()}
    return dict(missing=missing,source=sha(root/"paired-trial.csv"),checked=len(diff),maximum_error=max(diff),
             rows=y.size,paired=valid.sum(),by_station=valid.sum((1,2)),performance=scores,comparisons=controls,
             correlations=errorcor,all_eligible=raw_pairs,screen_descriptive_only=bar,release=False,
             days_extreme=worst_days(native["published"],forecasts["v3"],y,TEST)),valid

def temporal():
    clock=TIMES[:TRAIN]
    # Check prefix-only teachers and internal blocked predictions on the exact same hours.
    based=regular(OUT/"blocked.csv",clock,["prediction"])
    folds=json.loads((OUT/"folds.json").read_text())
    assert folds[2]==int(TIMES[TRAIN].astype(int)) and folds[1]==folds[0]+(folds[2]-folds[0])*3//4
    parts=[]
    for j in range(4):
        t=clock[j*58*24:(j+1)*58*24]
        p=regular(OUT/f"prefix{j+1}.csv",t,["prediction"])
        parts.append(p["prediction"])
    early=np.concatenate(parts,axis=1)
    blocked=based["prediction"]
    y=based["truth"]
    keep=np.isfinite(early+blocked+y)
    slices={"all":np.ones(len(clock),bool),"last_fit":clock.astype(int)>=folds[1]}
    for j in range(4):slices["block"+str(j+1)]=np.arange(len(clock))//(58*24)==j
    def segment(t):
        p,q,actual,ok=[v[:,t] for v in (early,blocked,y,keep)]
        assert np.isfinite(p+q+actual).any()
        return dict(rows=ok.size,nt=int(t.sum()),different_masks=int(np.sum(np.isfinite(p)!=np.isfinite(q))),
                    expanding=metrics(p,actual,mask=ok),blocked=metrics(q,actual,mask=ok),
                    delta=regions(abs(p-actual),abs(q-actual)))
    return dict(folds=folds,parts={k:segment(t) for k,t in slices.items()})

def seeds(root=OUT):
    z=regular(root/"seeds.csv",TIMES,SEEDS)
    y=z["truth"]
    verify={}
    for k in ("early","last"):
        for s in ("","_sd"):
            stack=np.stack([z[k+str(i)+s] for i in range(1,4)])
            average=np.sqrt((stack*stack).mean(0)) if s else stack.mean(0)
            centre=z[k+"0"+s]
            np.testing.assert_allclose(average,centre,atol=1.2e-5,rtol=1e-7,equal_nan=True)
            verify[k+s]=np.nanmax(abs(average-centre))
    windows={"rehearsal":slice(0,TRAIN),"final":slice(TRIAL,None)}
    perf={}
    for name,t in windows.items():
        truth=y[:,t]
        keep=np.isfinite(truth)&np.logical_and.reduce([np.isfinite(z[k][:,t]) for k in SEEDS])
        def loss(key):
            return np.where(keep,abs(z[key][:,t]-truth),np.nan)
        points=[k for k in SEEDS if not k.endswith("_sd")]
        results={}
        for k in points:
            m,s=z[k][:,t],z[k+"_sd"][:,t]
            results[k]=metrics(m,truth,s,keep)
            results[k]["by_lead"]=[metrics(m[:,:,j],truth[:,:,j],s[:,:,j],keep[:,:,j]) for j in range(3)]
        diff={str(i):regions(loss("early"+str(i)),loss("last"+str(i))) for i in range(4)}
        ensembles={k:float(np.mean(np.std(np.stack([z[k+str(i)][:,t][keep] for i in range(1,4)]),axis=0)))
                  for k in ("early","last")}
        perf[name]=dict(rows=keep.size,pairs=int(keep.sum()),scores=results,early_versus_late=diff,dispersion=ensembles)
    perf["max_error"]=verify
    return perf

def scales(native,y,school,keep,old,root=OUT):
    out={}
    published=native["published"]
    reach=np.array(school["reach"])
    for k in ("own","published"):
        m,s=native[k],native[k+"_spread"]
        calibrated=metrics(m,y,s,keep,reach)
        normal=metrics(m,y,s,keep)
        rows=[metrics(m[:,:,j],y[:,:,j],s[:,:,j],keep[:,:,j],reach[j]) for j in range(3)]
        out[k]=dict(normal=normal,declared_80=calibrated['p80'],by_lead=rows)
    delayed=regular(root/"lagged.csv",TEST,FIELDS,True)
    for key in ("truth","models"):np.testing.assert_array_equal(delayed[key],native[key])
    prior=old["J1"].astype(float)
    out["reliable"]={}
    for name,row in [("nominal",native),("delayed",delayed)]:
        out["reliable"][name]=reliability(row["published"],row["published_spread"],y,prior,keep)
    mask=keep&np.isfinite(delayed["published"]+delayed["published_spread"])
    a=normal_losses(published,native["published_spread"],y,prior)
    b=normal_losses(delayed["published"],delayed["published_spread"],y,prior)
    out["lag"]={k:pair_details(np.where(mask,a[k],np.nan),np.where(mask,b[k],np.nan),TEST) for k in a}
    out["delayed"]=metrics(delayed["published"],y,delayed["published_spread"],mask,reach)
    out["lag_v3"]=regions(np.where(mask,abs(old["v3"]-y),np.nan),np.where(mask,b["mae"],np.nan))
    return out

def daypart(d,side,kind,stations):
    z=d[(d["side"]==side.encode())&np.isin(d["city"],np.array(stations,dtype="S64"))]
    mask={"reported":z["reports"]>=17,"p90":10*z["reports"]>=9*z["hours"],
          "complete":z["complete"]==1}[kind]
    arms=["models","hourly","trees","paths","point"]
    keep=mask&np.isfinite(z["truth"])&np.logical_and.reduce([np.isfinite(z[k]) for k in arms])
    y=z["truth"].astype(float)
    counts={s:int((keep&(z["city"]==s.encode())).sum()) for s in stations}
    good=[s for s,n in counts.items() if n>0]
    index=np.array([stations.index(x.decode()) for x in z["city"]])
    def means(x,live):
        num=np.bincount(index[ live ],weights=x[live])
        den=np.bincount(index[ live ])
        return num[den>0]/den[den>0]
    def level(rows):
        if not rows.any():return None
        a={k:means(abs(z[k]-y),rows) for k in arms}
        gains={k:float(np.mean(100*(1-a["point"]/v))) if np.all(v>0) else None for k,v in a.items() if k!="point"}
        low=z["low"].astype(float)
        high=z["high"].astype(float)
        ok=rows&np.isfinite(low+high)&(low<=high)
        band=None
        if ok.any():
            score=high-low+10*np.maximum(low-y,0.)+10*np.maximum(y-high,0.)
            band=dict(n=ok.sum(),coverage=means((low<=y)&(y<=high),ok).mean(),width=means(high-low,ok).mean(),
                      interval_score=means(score,ok).mean(),crossed=int((rows&(low>high)).sum()))
        return dict(n=rows.sum(),cities=len(a["point"]),mae={k:v.mean() for k,v in a.items()},gain=gains,interval=band,
                    bias=means(z["point"]-y,rows).mean(),within_one=means(abs(z["point"]-y)<=1.,rows).mean())
    return dict(potential=len(z),eligible=mask.sum(),pairs=keep.sum(),stations=len(good),counts=counts,
                omitted=[s for s in stations if s not in good],all=level(keep),
                leads=[level(keep&(z["lead"]==k)) for k in range(1,4)])

def event_scores(e,key,stations):
    z=e[np.isin(e["city"],np.array(stations,dtype="S64"))]
    y,p,q=(z[k].astype(float) for k in (key,key+"_raw",key+"_coherent"))
    ok=np.isfinite(y+p+q)
    assert np.isin(y[ok],[0.,1.]).all()
    if not ok.any():return dict(rows=0)
    def single(s,valid):
        if not valid.any():return None
        a,b=s[valid],y[valid]
        assert (a>=0.).all() and (a<=1.).all()
        bins=np.minimum((a*10).astype(int),9)
        state=[]
        for j in np.unique(bins):
            take=bins==j
            state.append((j,int(take.sum()),a[take].mean(),b[take].mean()))
        return dict(pairs=len(a),events=int(b.sum()),brier=float(((a-b)**2).mean()),hit=float(((a>=.5)==b).mean()),
                    expected=a.mean(),actual=b.mean(),bins=state)
    def compare(v):
        return dict(raw=single(p,v),coherent=single(q,v),changes=int((v&(p!=q)).sum()))
    by={s:compare(ok&(z["city"]==s.encode())) for s in stations}
    present=[s for s,r in by.items() if r["raw"]]
    return dict(rows=len(z),observed=np.isfinite(y).sum(),pairs=int(ok.sum()),pooled=compare(ok),
                equal_station={k:np.mean([by[s][k]["brier"] for s in present]) for k in ("raw","coherent")},
                leads=[compare(ok&(z["lead"]==k)) for k in (1,2,3)],by_station=by)

def main():
    metrics0=json.loads((HERE/"metrics.json").read_text())
    with gzip.open(HERE/"bundle.json.gz","rt") as f:bundle=json.load(f)
    school=bundle["workshop"]["school"]
    native,raw,_=panel()
    hourly_card(native,metrics0,school)
    y=native["truth"]
    results,keep=compare_panel(native,raw,y,school)
    print("hourly verified",results["paired"],results["maximum_error"],flush=True)
    d,e,by_city=calendar(metrics0)
    report=dict(hourly=results,calendar=by_city,
                tree_weight=school["trees"],reach=school["reach"],trust=school["trust"],trained_through=bundle["trained_through"])
    report["extremes"]={side:{case:{region:daypart(d,side,case,CITIES[ids]) for region,ids in REGIONS.items()}
                        for case in ("reported","p90","complete")} for side in ("max","min")}
    report["weather"]={key:{region:event_scores(e,key,CITIES[ids]) for region,ids in REGIONS.items()}
                       for key in ("rain","storm")}
    print("days verified",len(d),len(e),flush=True)
    report["intervals"]=scales(native,y,school,keep,raw)
    report["transfer"]=decompose(inputs(),native["published"],native["published_spread"])
    report["chronology"]=temporal()
    print("chronology verified",flush=True)
    report["seeds"]=seeds()
    files=["rust.csv","lagged.csv","seeds.csv","blocked.csv","folds.json","paired-trial.csv","paired-trial.json"]
    files += ["prefix%d.csv"%i for i in range(1,5)]
    files += ["trial/"+s for s in ("bundle.json.gz","metrics.json","early.json","days.csv","events.csv","blocked.bin")]
    report["artifacts"]={f:sha(OUT/f) for f in files}
    dump(report,"native")
    for k,result in results["comparisons"].items():print(k,result["all"]["gain"],result["all"]["ci"])
    print("promotion",False)

def instrument(mode):
    native,raw,y=panel()
    keep=np.logical_and.reduce([np.isfinite(x) for x in raw.values()])
    compare={}
    for base in ("v3","J1"):
        name="native-"+base
        values=(TEST,y,np.where(keep,raw[base],np.nan),np.where(keep,native["published"],np.nan))
        compare[base]=summarize(name,values,mode)
    if mode=="check":dump(compare,"instrument-native")
if __name__=="__main__":
    if len(sys.argv)>1:instrument(sys.argv[1])
    else:main()
