"""Weather assessment of H51. The rules of 51 and 51a are conjunctions.
Both placebo failures and results of ablations are reported without promotion.
"""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr, ndtri, expit
sys.path.insert(0,str(Path(__file__).resolve().parent))
from flux_audit import A, ARMS, Panel, TEST, HOURS, cdf, filehash
from native_tables import regular, FIELDS, TEST as TIMES
from study import CITIES, arms, regions, paired, TRIAL
from measure import avg, metrics, normal_losses
from schedule_review import check, immutable_json, R48
from instrument import summarize
from calendar_check import compare as calendar

assert TRIAL==TEST and len(TIMES)==HOURS-TEST
BASE=["lagged","v3","J1","pilot"]
COLS=BASE+ARMS[1:]
LOSSES=("mae","crps")
REGIONS=dict(all=slice(None),br=slice(4),other=slice(4,None))
Q80=ndtri(.9)
Q95=ndtri(.975)


def load(panel,extra):
    reference=regular(R48/("lagged.csv" if extra==0 else "lag2.csv"), TIMES, FIELDS, True)
    y=panel.targets(HOURS)[:,TEST:]
    y=np.broadcast_to(y[...,None],reference["truth"].shape)
    np.testing.assert_array_equal(reference["truth"],y)
    raw=panel.inputs(HOURS,extra)[:,TEST:]
    data=panel.forecasts(extra)
    verification=panel.scores(extra)
    audit=json.loads((panel.path/"audit-verify.json").read_text())[extra]
    assert audit["forecast_sha256"]==filehash(panel.path/f"forecast{extra}.bin")
    assert audit["scores_sha256"]==filehash(panel.path/f"scores{extra}.bin")
    assert np.isfinite(data).all()
    assert np.array_equal(np.isfinite(verification),np.broadcast_to(np.isfinite(y)[...,None,None],verification.shape))
    assert np.array_equal(data[...,0,0],raw[...,21])
    points={name:data[...,k,0] for k,name in enumerate(ARMS)}
    points.update(lagged=reference["published"],pilot=raw[...,21])
    sd={"lagged":reference["published_spread"],"pilot":raw[...,22]}
    old=arms()
    points.update({key:old[key][:,TEST:].astype("f").astype(float) for key in ("v3","J1")})
    assert all(a.shape==y.shape and np.isfinite(a).all() for a in list(points.values())+list(sd.values()))
    assert all(a.min()>0 for a in sd.values())
    return y,points,sd,data,verification


def series(path,y,points):
    """Do not truncate H51 outputs to 32-bit. Serialize each key including missing truths."""
    tmp=path.with_suffix(".part")
    with tmp.open("w") as f:
        f.write("city,hour,lead,truth,"+",".join(COLS)+"\n")
        labels=np.datetime_as_string(TIMES,unit="h")
        for city,name in enumerate(CITIES):
            forecast=np.stack([y[city],*(points[key][city] for key in COLS)],axis=-1)
            for t,hour in enumerate(labels):
                for l in range(3):
                    line=",".join(format(v,".17g") for v in forecast[t,l])
                    f.write(f"{name},{hour},{l+1},{line}\n")
    if path.exists():
        assert filehash(path)==filehash(tmp)
        tmp.unlink()
    else:
        tmp.rename(path)


def reliability(p,event,ok):
    a,b=p[ok],event[ok]
    assert ((a>=-1e-10)&(a<=1+1e-10)).all()
    bins=np.clip((10*a).astype(int),0,9)
    table=[]
    for j in range(10):
        use=bins==j
        if use.any():
            table.append(dict(bin=j,n=int(use.sum()),predicted=a[use].mean(),observed=b[use].mean()))
    gap=sum(t["n"]*abs(t["predicted"]-t["observed"]) for t in table)/len(a)
    return dict(bins=table,absolute_gap=gap,brier=float(np.mean((a-b)**2)))


def summarize_case(m,y,crps,lo,hi,pit,probabilities,anchor):
    ok=np.isfinite(y)
    f=lambda z:float(avg(z,ok).mean())
    result=metrics(m,y)
    result.update(crps=f(crps),max_too_warm=float(np.nanmax(m-y)),
                  max_too_cold=float(np.nanmax(y-m)))
    for level in [80,95]:
        l,h=lo[level],hi[level]
        assert np.all(l<=m) and np.all(m<=h)
        score=(h-l)+2/(1-level/100.)*(np.maximum(l-y,0)+np.maximum(y-h,0))
        result[f"p{level}"]=dict(coverage=f((l<=y)&(y<=h)),width=f(h-l),
                                  low=f(y<l), high=f(y>h),score=f(score))
    # The two events are fixed by the *same* reference for every competitor.
    cold,warm,hit=probabilities
    risk=crps+.5*((cold-(y<anchor-1))**2+(warm-(y>anchor+1))**2)
    assert np.isfinite(risk[ok]).all() and np.min(crps[ok])>=0.
    result.update(pit_histogram=np.histogram(pit[ok],np.linspace(0,1,11))[0],
        pit_mean=f(pit), decision=f(risk),
        cold=reliability(cold,y<anchor-1,ok),warm=reliability(warm,y>anchor+1,ok),
        own_hit=reliability(hit,abs(y-m)<=1.,ok))
    return result,dict(mae=abs(m-y),crps=crps,decision=risk)


def cards(y,points,sd,data,verification):
    ref=points["lagged"]
    cards,losses={},{}
    for name in BASE+ARMS:
        m=points[name]
        if name in ("v3","J1"):
            cards[name]=metrics(m,y)
            losses[name]=dict(mae=abs(m-y))
            continue
        if name in sd:
            s=sd[name]
            lo={80:m-Q80*s,95:m-Q95*s}
            hi={80:m+Q80*s,95:m+Q95*s}
            crps=normal_losses(m,s,y,ref)["crps"]
            pit=ndtr((y-m)/s)
            p=(ndtr((ref-1-m)/s),ndtr((m-ref-1)/s),2*ndtr(1/s)-1)
        else:
            k=ARMS.index(name)
            law=data[...,k,:]
            lo={80:law[...,3],95:law[...,2]}
            hi={80:law[...,4],95:law[...,5]}
            pit,crps=verification[...,k,0],verification[...,k,1]
            density=law[...,7:].reshape(-1,20)
            cum=np.column_stack((np.zeros(len(density)),density.cumsum(axis=1)/20))
            def evaluate(t):
                u=expit((t-points["pilot"])/(A*sd["pilot"]))
                return cdf(u.reshape(-1),density,cum).reshape(y.shape)
            p=(evaluate(ref-1),1.-evaluate(ref+1),law[...,6])
        cards[name],losses[name]=summarize_case(m,y,crps,lo,hi,pit,p,ref)
        if name in ARMS:
            cards[name]["mean_as_point"]=metrics(data[...,ARMS.index(name),1],y)
    return cards,losses


def delta(losses,old,new,keys=LOSSES):
    return {score:regions(losses[old][score],losses[new][score]) for score in keys}


def breakdown(losses,old,new):
    out={}
    for key in LOSSES:
        a=losses[old][key]
        b=losses[new][key]
        main=regions(a,b)
        main["lead"]=[regions(a[...,l],b[...,l]) for l in range(3)]
        main["joint_cities_weeks"]=[int(np.sum(main["all"][k]>0)) for k in ("by_city","by_week")]
        # Deleting a cluster is a diagnostic of practical sensitivity.
        main["delete_city"]=[paired(np.delete(a,i,axis=0),np.delete(b,i,axis=0),draws=0)["gain"]
                             for i in range(len(a))]
        main["delete_week"]=[paired(np.delete(a,np.s_[i*168:i*168+168],axis=1),
                                    np.delete(b,np.s_[i*168:i*168+168],axis=1),draws=0)["gain"]
                             for i in range(18)]
        out[key]=main
    return out

def physical_limits(y,points,sd):
    m=points["pilot"]
    radius=sd["pilot"]*A*np.log(14/5)
    b=points["full"]
    err=abs(y-m)
    irreducible=np.maximum(0,err-radius)
    assert np.all(abs(b-m)<=radius+1e-10)
    assert np.nanmin(abs(b-y)-irreducible)>=-1.e-10
    ref=abs(y-points["lagged"])
    f=lambda v:float(avg(v,np.isfinite(y)).mean())
    return dict(median_limit_sd=float(A*np.log(14/5)),mean_radius=f(radius),
                outside=f(err>radius),reachable_within_one=f(irreducible<=1),
                cannot_match_reference=f(irreducible>ref),lower_mae=f(irreducible),
                mean_movement=f(abs(b-m)),maximum_movement=float(np.max(abs(b-m))),
                mean_fraction_used=f(abs(b-m)/radius),maximum_fraction_used=float(np.max(abs(b-m)/radius)))


def rules(report):
    c=report["metrics"]
    a=c["lagged"]
    b=c["full"]
    trial=report["primary"]
    stats=report["comparisons"]
    checks={}
    for k in LOSSES:
        z=trial[k]
        q=z["all"]
        checks[k]=dict(minimum=q["gain"]>=.50,student=q["ci"][0]>0,bootstrap=q["bootstrap"][0]>0,
            cities=q["better_cities"]>=10,weeks=q["better_weeks"]>=12,
            br=z["br"]["gain"]>0,each_lead=all(item["all"]["gain"]>0 for item in z["lead"]),
            pilot=stats["pilot"][k]["all"]["gain"]>0,logistic=stats["logistic"][k]["all"]["gain"]>0,
            static=stats["static"][k]["all"]["gain"]>0,
            magnitude=stats["magnitude"][k]["all"]["gain"]>0,
            no_old_gain=report["placebo_old"][k]["all"]["gain"]<=0,
            no_residual_gain=report["placebo_residual"][k]["all"]["gain"]<=0,
            delayed=report["delayed"][k]["all"]["gain"]>=0)
    # Also check that the successes were at the same cities and dates.
    count=lambda slot:int(np.sum((trial["mae"]["all"][slot]>0)&(trial["crps"]["all"][slot]>0)))
    p=max(trial[k]["all"]["p"] for k in LOSSES)
    same_cities=count("by_city")
    same_weeks=count("by_week")
    more=dict(p_threshold=p<.01,both_in_ten_cities=same_cities>=10,both_in_twelve_weeks=same_weeks>=12,
        v3=stats["v3"]["mae"]["all"]["gain"]>=.50,J1=stats["J1"]["mae"]["all"]["gain"]>=0.,
        rmse=b["rmse"]<=a["rmse"],within_one=b["within_one"]>=a["within_one"],
        complete=report["schedule"]["scheduled"]["lagged__full"]["complete"])
    for level in (80,95):
        k=f"p{level}"
        more[k+"_score"]=b[k]["score"]<=a[k]["score"]
        more[k+"_coverage"]=abs(b[k]["coverage"]-level/100)<=abs(a[k]["coverage"]-level/100)
    checks["joint"]=more
    failed=[f"{name}.{rule}" for name,group in checks.items() for rule,ok in group.items() if not ok]
    return dict(checks=checks,failed=failed,p_joint=p,both_cities=same_cities,both_weeks=same_weeks,
                verdict="reject" if failed else "open_screen_only",release=False)


def verify_totals(report,points,y,path):
    expected=json.loads(path.read_text())
    assert expected["weeks"]==18 and expected["tail"]==0
    assert expected["missing"]==[int(np.isnan(y).sum())]+[0]*len(COLS)
    max_diff=0.
    for name in COLS:
        for group,sel in REGIONS.items():
            for l in range(4):
                ix=(sel,slice(None)) if not l else (sel,slice(None),l-1)
                metric=metrics(points[name][ix],y[ix])
                result=paired(abs(points["lagged"][ix]-y[ix]),abs(points[name][ix]-y[ix]),draws=0)
                stats=expected[name][group][l]
                verify={**{k:result[k] for k in ["gain","se","kept","by_city","by_week","mean_b"]},
                        **{k:metric[k] for k in ["bias","within_one","rmse"]}}
                assert set(stats)==set(verify)
                for k in stats:
                    diff=np.max(abs(np.asarray(stats[k])-verify[k]))
                    max_diff=max(max_diff,float(diff))
                    assert diff<1.e-10,(name,group,l,k,diff)
    report["max_pairing_error"]=max_diff


def run(action):
    assert action in ("write","check")
    panel=Panel("separated")
    y,points,sd,data,verification=load(panel,0)
    truth=y[...,0]
    root=panel.path
    if action=="write":
        series(root/"point.csv",y,points)
        summarize("flux",(TIMES,truth,points["lagged"],points["full"]),"write")
        return
    metrics_main,losses=cards(y,points,sd,data,verification)
    report=dict(metrics=metrics_main,primary=breakdown(losses,"lagged","full"),
                physical_limits=physical_limits(y,points,sd))
    report["comparisons"]={name:delta(losses,name,"full",("mae",) if name in ("v3","J1") else LOSSES)
                           for name in ("v3","J1","pilot","logistic","static","magnitude","residual","old")}
    report["decision"]=delta(losses,"lagged","full",("decision",))
    report["placebo_old"]=delta(losses,"static","old")
    report["placebo_residual"]=delta(losses,"logistic","residual")
    with gzip.open(R48/"trial/bundle.json.gz","rt") as f:
        reach=np.asarray(json.load(f)["workshop"]["school"]["reach"])
    report["native_calibrated"]=metrics(points["lagged"],y,sd["lagged"],q80=reach)["p80"]
    # Rerun the complete frozen forecasts and comparator with the extra lag.
    y2,point2,sd2,data2,truth2=load(panel,1)
    np.testing.assert_array_equal(y2,y)
    records,delay=cards(y2,point2,sd2,data2,truth2)
    report["delayed"]=delta(delay,"lagged","full")
    report["delay_metrics"]={k:records[k] for k in ("lagged","full")}
    report["lag_shift"]={k:metrics(point2[k],points[k]) for k in ("full","lagged")}
    # Oslo has the same prescribed service delay in both runs.
    for k in ("full","lagged"):
        np.testing.assert_array_equal(point2[k][8],points[k][8])
    report["instrument"]=summarize("flux",(TIMES,truth,points["lagged"],points["full"]),"check")
    report["schedule"]=check(root/"paired.json",truth,{k:points[k] for k in COLS},BASE,precision="f8")
    verify_totals(report,points,y,root/"paired.json")
    cal=json.loads((root/"calendar.json").read_text())
    report["calendar"]={k:calendar(truth,points[k],points["full"],cal[k],precision="f8") for k in BASE}
    report["decision_gate"]=rules(report)
    immutable_json(root/"verdict.json",report)
    for k in LOSSES:
        a=report["primary"][k]["all"]
        print(k,a["gain"],a["ci"],a["bootstrap"],a["better_cities"],a["better_weeks"])
    print(report["decision_gate"]["verdict"],report["decision_gate"]["failed"])


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable checks")
    run(sys.argv[1])
