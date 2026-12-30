"""Amendment 48. Compare new preparation to replication without touching the sealed data.
Models have a fixed name. A missing value is an explicit abstention on an immutable calendar.
"""
import gzip,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import OUT,CITIES,TIMES,TRIAL,sha,regions,write_panel
from native_tables import panel,regular,TEST,SEEDS,hourly_card,calendar,materialize
from native_review import seeds,scales,daypart,event_scores,compare_panel,REGIONS
from schedule_review import check,R48,immutable_json,plans
from measure import metrics,normal_losses
from transport_audit import inputs,decompose

def inputs_both():
    a,x,y=panel()
    b,z,label=panel(R48)
    np.testing.assert_array_equal(y,label)
    for k in ("v3","J3","J1"):np.testing.assert_array_equal(x[k],z[k])
    for k in ("models","truth"):np.testing.assert_array_equal(a[k],b[k])
    # Never condition on agreement of two refitted arms.
    hold={**x,**{k+"48":z[k] for k in ("trees","own","published")}}
    for m,root,tag in ((a,OUT,""),(b,R48,"48")):
        v=regular(root/"seeds.csv",TIMES,SEEDS)
        # Includes the recurrent memory of the raw network, excludes the analog logbook.
        for k,t in (("network","last0"),("network_spread","last0_sd")):
            m[k]=v[t][:,TRIAL:]
        hold["network"+tag]=m["network"].astype("f4")
    return a,b,y,hold

def create():
    for p in (R48/"paired-trial.csv",R48/"paired-both.csv"):
        assert not p.exists(),p
    a,b,y,hold=inputs_both()
    materialize(R48)
    write_panel(R48/"paired-both.csv",hold,y,TEST)
    print("wide",sha(R48/"paired-both.csv"),flush=True)

def against(a,b,y,name):
    x0,s0=a[name],a[name+"_spread"]
    x1,s1=b[name],b[name+"_spread"]
    assert np.array_equal(np.isfinite(x0),np.isfinite(s0))
    assert np.array_equal(np.isfinite(x1),np.isfinite(s1))
    # If the new arm cannot be issued, use the same original distribution and veto.
    ok=np.isfinite(y+x0+s0)
    present=np.isfinite(x1+s1)
    m=np.where(present,x1,x0)
    s=np.where(present,s1,s0)
    def losses(loc,sd):
        base=normal_losses(loc,sd,y,x0)
        return {k:np.where(ok,v,np.nan) for k,v in base.items()}
    v,w=losses(x0,s0),losses(m,s)
    def one(ix):
        result={k:regions(v[k][ix],w[k][ix]) for k in ("mae","crps")}
        result.update(original=metrics(x0[ix],y[ix],s0[ix],ok[ix]),
                      corrected=metrics(m[ix],y[ix],s[ix],ok[ix]),
                      missing=int(np.sum(ok[ix]&~present[ix])))
        return result
    panel=one(np.s_[:,:,:])
    gain=panel["mae"]["all"]
    return dict(overall=panel,leads=[one(np.s_[:,:,k]) for k in range(3)],
                material_loss=gain["gain"]<=-.5,ci_below_margin=gain["ci"][1]<=-.5,
                no_material_loss_in_interval=gain["ci"][0]>-.5,
                qualified=False)

def daydelta(d1,d2):
    # Prospective calendar of whole days. Incomplete-day sensitivity by the same groups.
    # Aggregated by station. No outcome-selected dates.
    for field in ("city","date","lead","first","hours","reports","complete","truth","models","side"):
        np.testing.assert_array_equal(d1[field],d2[field])
    result={}
    for name in ("max","min"):
        for variant,complete in (("reported",d1["reports"]>=17),("complete",d1["complete"]==1)):
            y=d1["truth"].astype(float)
            p=d1["point"].astype(float)
            q=d2["point"].astype(float)
            use=(d1["side"]==name.encode())&complete&np.isfinite(y+p)
            per_city=[]
            for c in CITIES:
                j=use&(d1["city"]==c.encode())
                if not j.any():continue
                x=np.where(np.isfinite(q),q,p)
                per_city.append(dict(city=c,count=j.sum(),missing=(j&~np.isfinite(q)).sum(),
                                     original=abs(y[j]-p[j]).mean(),corrected=abs(y[j]-x[j]).mean()))
            result[name+"_"+variant]=per_city
    return result

def compare():
    a,b,label,raw=inputs_both()
    wide=R48/"paired-both.json"
    fixed=["v3","J1","published","own","network"]
    scheduled=check(wide,label,raw,fixed)
    table=json.loads(wide.read_text())
    print("full calendar",scheduled["verified"],scheduled["max_error"],flush=True)
    y=a["truth"]
    new=R48/"trial"
    old=OUT/"trial"
    card=json.loads((new/"metrics.json").read_text())
    with gzip.open(new/"bundle.json.gz","rt") as f:bundle=json.load(f)
    school=bundle["workshop"]["school"]
    hourly_card(b,card,school)
    d1,e1,_=calendar(json.loads((old/"metrics.json").read_text()))
    d2,e2,dates=calendar(card,new)
    # Tree fitting has no dependence on network-pool normalization. A difference
    # invalidates the pipeline control. Preserve diagnostics even if this fails.
    invariants=dict(temperature=np.array_equal(a["trees"],b["trees"],equal_nan=True),
                    blocked=sha(old/"blocked.bin")==sha(new/"blocked.bin"),
                    rain=sha(old/"events.csv")==sha(new/"events.csv"))
    for k in ("city","date","first","lead","len","rain","storm"):
        np.testing.assert_array_equal(e1[k],e2[k])
    _,z,_=panel(R48)
    results,keep=compare_panel(b,z,y,school,R48)
    comparisons={k:against(a,b,y,k) for k in ("network","own","published")}
    for key,comp in comparisons.items():
        fixed=table["scheduled"][key][key+"48"]
        p=comp["overall"]["mae"]["all"]
        assert fixed["counts"]["fallback"]==comp["overall"]["missing"]
        np.testing.assert_allclose(p["gain"],fixed["relative_percent"],rtol=0.,atol=1e-10)
        print(key,"vs original",p["gain"],p["ci"],"missing",fixed["counts"]["fallback"],flush=True)
    def relative(k):
        r,q=k.split("__")
        x,m=raw[r].astype(float),raw[q].astype(float)
        eligible=np.isfinite(x+y)
        old=np.where(eligible,abs(x-y),np.nan)
        b=np.where(eligible,abs(np.where(np.isfinite(m),m,x)-y),np.nan)
        stats=regions(old,b)
        np.testing.assert_allclose(stats["all"]["gain"],table["scheduled"][r][q]["relative_percent"],
                                   atol=1e-10,rtol=0.)
        return stats
    vs={r+"__"+q:relative(r+"__"+q) for r in ("v3","J1")
        for q in ("published","published48","own","own48","network","network48","trees","trees48")}
    report=dict(invariants=invariants,comparisons=comparisons,scheduled=scheduled,against_historical=vs,
                days=daydelta(d1,d2),hourly=results,calendar=dates,trained_through=bundle["trained_through"],
                tree_weight=school["trees"],reach=school["reach"],trust=school["trust"],
                seeds=seeds(R48),intervals=scales(b,y,school,keep,z,R48),
                transport=decompose(inputs(),b["published"],b["published_spread"]),release=False)
    report["extremes"]={side:{case:{region:daypart(d2,side,case,CITIES[ids]) for region,ids in REGIONS.items()}
                        for case in ("reported","p90","complete")} for side in ("max","min")}
    report["weather"]={k:{region:event_scores(e2,k,CITIES[ids]) for region,ids in REGIONS.items()}
                       for k in ("rain","storm")}
    files=["rust.csv","lagged.csv","seeds.csv","paired-trial.csv","paired-trial.json",
           "paired-both.csv","paired-both.json","schedule-separated.json"]
    files+=["trial/"+s for s in ("bundle.json.gz","metrics.json","early.json","days.csv","events.csv","blocked.bin")]
    report["artifacts"]={f:sha(R48/f) for f in files}
    immutable_json(R48/"comparison.json",report)
    print("control agreement",invariants,flush=True)
    assert all(invariants.values()),invariants

if __name__=="__main__":
    {"prepare":create,"compare":compare}[sys.argv[1]]()
