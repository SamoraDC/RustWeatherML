"""Inputs of the independent native verification. Rebuild keys, calendars, eligibility and truth.
Dates of files are fixed, no recursive discovery or reads of an unseen period.
"""
from datetime import datetime,timezone,timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import gzip,json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import OUT,TIMES,CITIES,TRIAL,array,arms,write_panel,sha
from path_review import ZONES

HERE=OUT/"trial"
TEST=TIMES[TRIAL:]
TRAIN=232*24
assert TIMES[TRAIN]==np.datetime64("2025-09-21T00") and TRIAL==TRAIN+168
ORDER=["v3","J3","J1","trees","own","published"]
FIELDS=["models","trees","own","own_spread","published","published_spread"]
SEEDS=[name+str(seed)+s for name in ("early","last") for seed in range(4) for s in ("","_sd")]
DAYS="city,date,first,lead,side,hours,reports,complete,truth,models,hourly,trees,paths,low,point,high".split(",")
EVENTS="city,date,first,lead,len,rain,rain_raw,rain_coherent,storm,storm_raw,storm_coherent".split(",")
DTYPE={"city":"S64","hour":"S30","date":"S12","side":"S5","lead":"i8","first":"i8",
       "hours":"i8","reports":"i8","complete":"i8","len":"i8"}
def table(path,names):
    with path.open() as f:
        assert f.readline().strip().split(",")==names
    data=np.loadtxt(path,delimiter=",",skiprows=1,dtype=[(name,DTYPE.get(name,"f4")) for name in names])
    for key in names:
        if key not in DTYPE:assert not np.isinf(data[key]).any(),(path,key)
    return data

def labels(times):
    k=int(times[0].astype(int)-TIMES[0].astype(int))
    assert k>=0 and np.array_equal(times,TIMES[k:k+len(times)])
    return array("obs")[:,k:k+len(times)]

def regular(path,times,fields,iso=False):
    h=["city","hour","lead","truth"]+fields
    d=table(path,h)
    assert d.size==14*len(times)*3
    d=d.reshape(14,len(times),3)
    assert (d["city"]==np.asarray(CITIES,dtype="S64")[:,None,None]).all()
    text=np.datetime_as_string(times,unit="h") if iso else times.astype(int).astype(str)
    assert (d["hour"]==text.astype("S30")[None,:,None]).all()
    assert (d["lead"]==np.arange(1,4)).all()
    y=labels(times)[...,0,None]
    np.testing.assert_array_equal(d["truth"],np.broadcast_to(y,d.shape))
    values={name:d[name].astype(float) for name in h[3:]}
    for s in fields:
        if s.endswith(("_spread","_sd")):
            x=values[s]
            assert (x[np.isfinite(x)]>0).all()
            assert np.array_equal(np.isfinite(x),np.isfinite(values[s.rsplit("_",1)[0]]))
    return values

def panel(root=OUT):
    native=regular(root/"rust.csv",TEST,FIELDS,True)
    old=arms()
    forecasts={name:(old[name][:,TRIAL:] if name in old else native[name]).astype("<f4") for name in ORDER}
    truth=labels(TEST)[...,0]
    for k,p in forecasts.items():assert p.shape==(14,len(TEST),3) and not np.isinf(p).any()
    return native,forecasts,truth

def consensus():
    ensemble=array("T")[:,TRIAL:].astype(float)
    num=np.isfinite(ensemble).sum(-1)
    return np.where(num>0,np.nansum(ensemble,-1)/np.maximum(num,1),np.nan).astype("f4")

def materialize(root=OUT):
    native,forecasts,y=panel(root)
    np.testing.assert_array_equal(consensus(),native["models"])
    write_panel(root/"paired-trial.csv",forecasts,y,TEST)
    print("paired native",14*len(TEST)*3,sha(root/"paired-trial.csv"))

def score_errors(observed,predicted,got):
    e=(predicted.astype("f4")-observed.astype("f4")).astype(float)
    e=e[np.isfinite(e)]
    if not len(e):
        assert got is None
        return
    stats=dict(n=len(e),mae=abs(e).mean(),rmse=np.sqrt(np.mean(e*e)),bias=e.mean(),within_2c=(abs(e)<=2.).mean())
    assert set(stats)==set(got)
    for k,v in stats.items():np.testing.assert_allclose(v,got[k],rtol=0,atol=2e-12,err_msg=k)

def hourly_card(native,card,school):
    # The original card weights individual examples. The decision metric is by city.
    assert card["holdout_start"]=="2025-09-28" and card["holdout_end"]=="2026-01-31"
    ensemble=array("T")[:,TRIAL:]
    np.testing.assert_array_equal(consensus(),native["models"])
    sources=[native[k] for k in ("published","own","trees","models")]+[ensemble[...,j] for j in range(7)]
    assert len(card["hourly"])==len(sources)
    y=native["truth"]
    for m,record in zip(sources,card["hourly"]):
        for i,end in enumerate((14,4)):
            for k in range(3):
                score_errors(y[:end,:,k],m[:end,:,k],record["scores"][i][k])
    assert len(card["by_city"])==14
    for i in range(14):score_errors(y[i,:,0],native["published"][i,:,0],card["by_city"][i])
    p=native["published"].astype("f4")
    s=native["published_spread"].astype("f4")
    q=np.asarray(school["reach"],dtype="f4")
    assert q.shape==(3,) and np.isfinite(q).all() and np.min(q)>0.
    good=np.isfinite(y+p+s)
    covered=(p-q*s<=y)&(y<=p+q*s)
    assert abs(covered[good].mean()-card["coverage"][0])<1e-13

def keys():
    first=int(TEST[0].astype(int))
    last=first+len(TEST)
    for site,z in enumerate(ZONES):
        tz=ZoneInfo(z)
        stamp=datetime.fromtimestamp(first*3600,timezone.utc).astimezone(tz).replace(hour=0,minute=0,second=0)
        while int(stamp.timestamp()/3600)<last:
            next_day=stamp+timedelta(days=1)
            lo,hi=[int(v.timestamp())//3600 for v in [stamp,next_day]]
            if lo>=first and hi<=last:
                assert hi-lo in (23,24,25)
                yield site,stamp.date().isoformat(),lo,lo-first,hi-first
            stamp=next_day

def nan_equal(a,b):
    return a==b or np.isnan(a) and np.isnan(b)

def calendar(card,here=HERE):
    d=table(here/"days.csv",DAYS)
    e=table(here/"events.csv",EVENTS)
    obs=labels(TEST)
    models=consensus()
    k=0
    by_city=[0]*14
    for site,date,start,lo,hi in keys():
        by_city[site]+=1
        rows=obs[site,lo:hi]
        temp=rows[:,0]
        n=np.isfinite(temp).sum()
        length=len(rows)
        for lead in range(3):
            j=3*k+lead
            event=e[j]
            for row in (event,d[2*j],d[2*j+1]):
                assert row["city"].decode()==CITIES[site] and row["date"].decode()==date
                assert row["first"]==start and row["lead"]==lead+1
            assert event["len"]==length
            for name,col in (("rain",6),("storm",7)):
                z=rows[:,col]
                nflag=np.isfinite(z).sum()
                measured=float(np.nansum(z)>.5) if nflag*10>=7*length else np.nan
                assert nan_equal(event[name],measured)
            assert set(d[2*j:2*j+2]["side"])=={b"max",b"min"}
            for extreme in d[2*j:2*j+2]:
                op=np.nanmax if extreme["side"]==b"max" else np.nanmin
                truth=op(temp) if n>=17 else np.nan
                baseline=models[site,lo:hi,lead]
                plain=op(baseline) if np.isfinite(baseline).sum()>=20 else np.nan
                assert extreme["hours"]==length and extreme["reports"]==n and extreme["complete"]==int(n==length)
                assert nan_equal(extreme["truth"],truth) and nan_equal(extreme["models"],plain)
        k+=1
    assert len(d)==6*k and len(e)==3*k
    for ix,key in enumerate(("max","min"),1):
        z=d[d["side"]==key.encode()]
        good=np.isfinite(z["truth"])&np.isfinite(z["point"])
        valid=good&np.isfinite(z["low"])&np.isfinite(z["high"])&(z["low"]<=z["high"])
        inside=(z["truth"]>=z["low"])&(z["truth"]<=z["high"])
        assert abs(inside[valid].mean()-card["coverage"][ix])<1e-13
        for m,field in enumerate(("point","trees","paths","hourly","models")):
            for region,cities in enumerate((CITIES,CITIES[:4])):
                for l in range(3):
                    select=good&np.isin(z["city"],np.array(cities,dtype="S64"))&(z["lead"]==l+1)
                    score_errors(z["truth"][select],z[field][select],card[key][m]["scores"][region][l])
    return d,e,by_city
if __name__=="__main__":materialize()
