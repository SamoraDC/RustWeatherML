"""Calendar verification independent of model training and the Rust CSV scorer.

The set of eligible keys depends ONLY on the externally rebuilt thermometer and
one frozen reference. Unknown challengers pay exactly the matched reference loss,
and the release condition fails separately. Nothing here authorizes release.
"""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import OUT,CACHE,TIMES,array,arms,paired,sha
from native_tables import panel
from measure import metrics

R48=CACHE/"r48"

def immutable_json(path,data):
    def primitive(x):
        if isinstance(x,(np.generic,np.ndarray)):return x.tolist()
        raise TypeError(type(x))
    b=(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2,default=primitive)+"\n").encode()
    if path.exists():
        assert not path.is_symlink() and path.read_bytes()==b,path
    else:
        with path.open("xb") as f:f.write(b)

def plans(y,x,z):
    assert x.shape==z.shape and x.shape[1]%168==0 and x.ndim==3 and x.shape[2]==3
    assert y.shape==x.shape[:2]
    y=np.broadcast_to(y[...,None],x.shape)
    assert not np.isinf(y).any() and not np.isinf(x).any() and not np.isinf(z).any()
    ok=np.isfinite(y)&np.isfinite(x)
    missing=~np.isfinite(z)
    schedule=dict(scheduled=np.ones(x.shape,bool),missing_observation=~np.isfinite(y),
                  missing_reference=~np.isfinite(x),missing_challenger=missing,
                  eligible=ok,fallback=ok&missing)
    count={k:int(a.sum()) for k,a in schedule.items()}
    def level(axis):
        def totals(a):
            if axis==1:return a.reshape(len(x),-1,168,3).sum((0,2,3))
            return a.sum(tuple(j for j in range(3) if j!=axis))
        raw={k:totals(a) for k,a in schedule.items()}
        return [{k:int(a[j]) for k,a in raw.items()} for j in range(len(raw["eligible"]))]
    out=dict(counts=count,by_station=level(0),by_week=level(1),by_lead=level(2))
    out["complete"]=count["fallback"]==0 and all(row["eligible"]>0 for which in ("by_station","by_week","by_lead")
                                                for row in out[which])
    a=np.where(ok,abs(x-y),np.nan)
    b=np.where(ok,np.where(missing,x,z),np.nan)
    t=paired(a,abs(b-y),draws=0)
    assert t["empty_blocks"]==0
    m=metrics(b,y)
    return {**out,**{k:m[k] for k in ("mae","rmse","bias","within_one")},
            "mae_reference":metrics(x,y,mask=ok)["mae"],"relative_percent":t["gain"],
            "station_percent":t["by_city"],"week_percent":t["by_week"]}

def check(path,y,raw,fixed,precision="f4"):
    got=json.loads(path.read_text())
    s=got["scheduled"]
    n=got["weeks"]*168
    assert len(y[0])==n+got["tail"]
    y=y[:,:n].astype(float)
    forecasts={k:v[:,:n].astype(precision).astype(float) for k,v in raw.items()}
    assert set(s)==set(fixed)
    worst=0.
    fields=0
    flags={}
    for a,group in s.items():
        assert set(group)==set(raw)
        for b,record in group.items():
            expected=plans(y,forecasts[a],forecasts[b])
            assert set(record)==set(expected)
            for name,value in expected.items():
                r=record[name]
                if name in ("counts","by_station","by_week","by_lead","complete"):
                    assert r==value,(name,a,b)
                    fields+=1 if name=="complete" else (1 if name=="counts" else len(value))*6
                else:
                    assert np.shape(value)==np.shape(r)
                    fields+=np.size(value)
                    worst=max(worst,float(np.max(np.abs(np.subtract(value,r)))))
                    assert worst<1e-10,(a,b,name,worst)
            flags[a+"__"+b]=dict(complete=record["complete"],**record["counts"],
                                  gain=record["relative_percent"])
    return dict(verified=fields,max_error=worst,hours=n,tail=got["tail"],scheduled=flags,source=sha(path))

def witness():
    y=np.zeros((2,336),float)
    a=np.full((2,336,3),1.)
    b=a*.75
    b[0,0,0]=150.
    all_cases=plans(y,a,b)
    b[0,0,0]=np.nan
    skipped=plans(y,a,b)
    assert skipped["counts"]["eligible"]==2016 and skipped["counts"]["fallback"]==1
    assert skipped["mae"]>.75 and not skipped["complete"]
    assert all_cases["complete"]
    # An omission can still improve the score against a weak anchor. The veto is essential.
    assert skipped["relative_percent"]>all_cases["relative_percent"]
    b[1,1,1]=np.nan
    a[1,1,1]=np.nan
    y[0,2]=np.nan
    extra=plans(y,a,b)
    assert extra["counts"]["eligible"]==2012 and extra["counts"]["fallback"]==1
    return dict(before=all_cases["relative_percent"],after=skipped["relative_percent"],
                accepted=skipped["complete"],truth_keys=extra["counts"])

def main(mode):
    if mode=="legacy":
        path=OUT/"scheduled-legacy.json"
        got=json.loads(path.read_text())
        del got["scheduled"]
        assert got==json.loads((OUT/"reference-rust.json").read_text())
        report=check(path,array("obs")[...,0],arms(),["v3","J1"])
        root=OUT
    elif mode in ("native","separated"):
        root=OUT if mode=="native" else R48
        _,raw,y=panel(root)
        report=check(root/"paired-trial.json",y,raw,["v3","J1"])
    else:
        raise ValueError("legacy, native or separated")
    report["omission"]=witness()
    immutable_json(root/("schedule-"+mode+".json"),report)
    print(mode,report["verified"],report["max_error"],report["scheduled"]["v3__J1"])
if __name__=="__main__":main(sys.argv[1])
