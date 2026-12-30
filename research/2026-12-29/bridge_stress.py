"""Amendment 43. Influence and probability reliability of the frozen H41 forecasts.
No fitting. The resampling unit is a calendar day with all locations and horizons kept together.
"""
import json,sys
from pathlib import Path
import numpy as np
from scipy.special import ndtr
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import OUT, CITIES, RNG, dump, sha
SRC=OUT/"bridge/predictions.csv"
DAY=np.datetime64("2025-10-01T00")
DAYS=119
ARMS=("base","full")

def ratios(a,b):
    assert np.all(a>0.)
    return np.mean(100.*(1.-b/a),axis=-1)

def influence(loss,city,day):
    a,b=[np.bincount(day*14+city,weights=x,minlength=DAYS*14).reshape(DAYS,14) for x in loss]
    A,B=a.sum(0),b.sum(0)
    city_gains=100*(1.-B/A)
    omit_site=(city_gains.sum()-city_gains)/13
    omit_week=ratios(A-a.reshape(17,7,14).sum(1),B-b.reshape(17,7,14).sum(1))
    rng=np.random.default_rng(RNG)
    # 119 possible starts, 17 seven-day blocks. The end wraps to the beginning.
    day_index=((rng.integers(0,DAYS,size=(4096,17,1))+np.arange(7))%DAYS).reshape(4096,DAYS)
    frequency=np.zeros((len(day_index),DAYS),float)
    np.add.at(frequency,(np.arange(len(frequency))[:,None],day_index),1.)
    samples=ratios(frequency@a,frequency@b)
    # Stress a different dependence model. Stationary blocks have mean length seven.
    index=np.empty((4096,DAYS),int)
    index[:,0]=rng.integers(DAYS,size=len(index))
    for k in range(1,DAYS):
        index[:,k]=np.where(rng.random(len(index))<1/7,rng.integers(DAYS,size=len(index)),(index[:,k-1]+1)%DAYS)
    frequencies=np.zeros_like(frequency)
    np.add.at(frequencies,(np.arange(len(frequencies))[:,None],index),1.)
    stationary=ratios(frequencies@a,frequencies@b)
    total=ratios(A,B)
    kept=np.flatnonzero(omit_site<.50)
    return dict(gain=total,by_site=dict(zip(CITIES,city_gains)),omit_site=dict(zip(CITIES,omit_site)),omit_week=omit_week,
                below_after_removing=[CITIES[i] for i in kept],weekly_omissions_below=int((omit_week<.5).sum()),
                circular=np.quantile(samples,[.025,.975]),stationary=np.quantile(stationary,[.025,.975]))

def reliability(probability,event,weights):
    # Equal city, then equal pair within city. Ten fixed bins. Individual Brier
    # and its bin approximation must not be confused.
    assignment=np.minimum(9,np.floor(probability*10).astype(int))
    event=event.astype(float)
    mean=np.dot(weights,event)
    uncertainty=mean*(1.-mean)
    brier=np.dot(weights,(probability-event)**2)
    calibration=resolution=ece=0.
    bins=[]
    for k in range(10):
        keep=assignment==k
        if not np.any(keep):continue
        w=weights[keep]
        mass=w.sum()
        p=np.dot(w,probability[keep])/mass
        y=np.dot(w,event[keep])/mass
        calibration+=mass*(p-y)**2
        resolution+=mass*(y-mean)**2
        ece+=mass*abs(p-y)
        bins.append([k,int(keep.sum()),mass,p,y])
    return dict(brier=brier,frequency=mean,expected=np.dot(weights,probability),calibration=calibration,resolution=resolution,
                uncertainty=uncertainty,binned_brier=uncertainty+calibration-resolution,ece=ece,bins=bins)

def run():
    ix=(0,1,2,4,5,7,8,9,10)
    rows=np.loadtxt(SRC,delimiter=",",skiprows=1,usecols=ix)
    rows=rows[rows[:,1]<24*DAYS]
    assert len(rows)==233121 and np.isfinite(rows).all()
    city,hour,horizon=rows[:,:3].astype(int).T
    day=hour//24
    assert np.unique(city*100000+hour*10+horizon).size==len(rows)
    y,p,m0,s0,m1,s1=rows[:,3:].T
    mu=np.stack([m0,m1]);sd=np.stack([s0,s1])
    assert np.all(sd>0)
    z=(mu-y)/sd
    err=abs(mu-y)
    crps=(mu-y)*(2*ndtr(z)-1)+sd*(np.sqrt(2/np.pi)*np.exp(-.5*z*z)-1/np.sqrt(np.pi))
    result={"source":sha(SRC)}
    original=json.loads((OUT/"bridge.json").read_text())
    for key,loss in [("mae",err),("crps",crps)]:
        r=influence(loss,city,day)
        assert abs(r["gain"]-original["comparisons"]["full_vs_base"][key]["all"]["gain"])<1e-10
        result[key]=r
        print(key,r["gain"],r["circular"],r["stationary"],r["below_after_removing"],r["weekly_omissions_below"])
    weights=1./np.bincount(city)[city]/14.
    events={}
    for label,sign in [("lower",-1.),("upper",1.)]:
        outcome=(y-p)*sign>1.
        probabilities=ndtr((sign*(mu-p)-1.)/sd)
        events[label]={name:reliability(forecast,outcome,weights) for name,forecast in zip(ARMS,probabilities)}
        print(label,[(round(v["brier"],7),round(v["ece"],7)) for v in events[label].values()])
    result["common_events"]=events
    worst={}
    for k,key in enumerate(ARMS):
        used=set()
        bad=[]
        for i in np.argsort(-err[k],kind="stable"):
            valid=int(hour[i]+horizon[i])
            if valid//24 in used: continue
            used.add(valid//24)
            bad.append(dict(city=CITIES[city[i]],issue=str(DAY+int(hour[i])),valid=str(DAY+valid),
                            horizon=horizon[i],truth=y[i],anchor=p[i],five=m0[i],full=m1[i],
                            abs_error=err[k,i],difference=err[0,i]-err[1,i]))
            if len(bad)==20:break
        assert len(bad)==20
        worst[key]=bad
    result["twenty_worst_distinct_days"]=worst
    dump(result,"bridge-stress")

if __name__=="__main__":
    run()
