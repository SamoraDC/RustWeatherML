"""L4. Audit the Rust daily reconstruction, conditional sample and inference on cells and weeks."""
from pathlib import Path
import json,sys
import numpy as np
from scipy import stats
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import OUT, OLD, DATA, dump, sha
sys.path.insert(0,str(OLD))
import arnes

BASE=OUT/"regions"
T=17544
N=541
OCT=242
DAYS=365-OCT
BLOCKS=DAYS//7
M=json.loads((BASE/"hours.json").read_text())
CELL=np.array(M["cells"])
assert M["cut"]==359*24 and M["time_steps"]==T


def cluster(a,b,cell=CELL):
    # Influence function of the equal-station relative skill. Keep all stations in each weekly shock.
    valid=(a.sum(1)>0)
    weeks=a.sum(0)>0
    x,y=a[valid][:,weeks],b[valid][:,weeks]
    groups,index=np.unique(cell[valid],return_inverse=True)
    n,w=x.shape
    c=len(groups)
    assert w>1 and c>1 and np.isfinite(x+y).all()
    ref=x.sum(1,keepdims=True)
    relative=y.sum(1,keepdims=True)/ref
    gi=100*(1-relative)
    g=gi.mean()
    contributions=((gi-g)/w+100*(relative*x-y)/ref)/n
    aggregated=np.zeros((c,w))
    np.add.at(aggregated,index,contributions)
    assert abs(aggregated.sum())<1e-10
    cv=aggregated.sum(1).var(ddof=1)*c
    wv=aggregated.sum(0).var(ddof=1)*w
    interaction=(aggregated**2).sum()
    variance=max(cv,wv,cv+wv-interaction)
    sd=np.sqrt(variance)
    df=min(c,w)-1
    q=stats.t.ppf(.975,df)
    p=stats.t.sf(g/sd,df)
    ci=[g-q*sd,g+q*sd]
    check=arnes.ganho_pool(a,b,cell)
    assert abs(p-check["p"])<1e-10 and abs(g-check["ganho"])<.000501
    assert np.max(np.abs(np.array(ci)-check["ic"]))<.000501
    return dict(gain=g,ci=ci,p=p,stations=n,cells=c,weeks=w,
                better=int((gi>0).sum()),median=np.median(gi),se=sd,cell_se=np.sqrt(cv),time_se=np.sqrt(wv),
                wins_weeks=int((((x-y)/ref).mean(0)>0).sum()))


def eligibility():
    # Independent start, calendar, reported target and station identity. The reader never uses mixed periods.
    raw=np.load(DATA.parent/"explora_pool/obs.npy",mmap_mode="r",allow_pickle=False)
    temp=DATA.parent/"explora_pool/Z_T.npy"
    all_forecasts=np.load(temp,mmap_mode="r",allow_pickle=False)
    assert raw.shape==(618,T,10) and all_forecasts.shape[:2]==(618,T)
    truth=np.full((N,DAYS,2),np.nan)
    mask=np.zeros((N,DAYS),bool)
    for i,station in enumerate(M["stations"]):
        v=raw[station,-DAYS*24:,0].reshape(DAYS,24)
        q=all_forecasts[station,-DAYS*24:]
        mask[i]=np.isfinite(v).all(1) & np.isfinite(q).any(-1).reshape(DAYS,24).all(-1)
        truth[i]=np.stack([v.min(1),v.max(1)],axis=1)
    return mask,truth


def check_sample(rows):
    # Independently reproduce the path median and the twelve predictors in one held-out station per fold.
    data=np.memmap(BASE/"hours.f32","<f4",mode="r",shape=(N,T,61))
    weather=[2+M["inputs"].index(v) for v in ("std","ws","cloud","rad")]
    maxerr=0.
    for k,split in enumerate(M["splits"]):
        pred=np.memmap(BASE/f"region-{k}.f32","<f4",mode="r",shape=(N,365,24,2))
        source=[]
        for i in split["train"]:
            m,s=pred[i,:120].astype(float).transpose(2,0,1)
            y=data[i,T-8760:T-8760+120*24,0].reshape(120,24).astype(float)
            z=(25.*(y-m))/s
            z=z[np.isfinite(z).all(1)]
            source.append(np.sign(z)*np.minimum(np.floor(np.abs(z)+.5),127)/25)
        archive=np.concatenate(source)
        archive=archive[np.arange(200)*len(archive)//200]
        matrix=rows[rows[:,0]==k]
        first=int(matrix[0,1])
        ridge=json.loads((BASE/f"ridge-{k}.json").read_text())[0]
        for row in matrix[matrix[:,1]==first]:
            d=int(row[2])
            m,s=pred[first,d].astype(float).T
            paths=m+archive*s
            reference=np.median(np.stack([paths.min(1),paths.max(1)],1),0)
            weather_day=data[first,T-8760+d*24:T-8760+(d+1)*24][:,weather].astype(float)
            x=np.array([m.mean(),m.ptp() if hasattr(m,"ptp") else np.ptp(m),m.max(),m.min(),
                          s.mean(),s.max(),s[m.argmax()],s[m.argmin()],*np.nanmean(weather_day,0)])
            z=np.nan_to_num((x-ridge["mean"])/ridge["sd"])
            fit=reference+np.array(ridge["shift"])+np.array(ridge["weight"])@z
            maxerr=max(maxerr,np.abs(row[5:9]-np.concatenate([reference,fit])).max())
    assert maxerr<1e-9
    return maxerr


def review():
    restore=json.loads((BASE/"restore.json").read_text())
    assert restore==json.loads((BASE/"complete.json").read_text()) and restore["failures"]==0
    mask,truth=eligibility()
    rows=np.loadtxt(BASE/"daily.csv",delimiter=",",skiprows=1,ndmin=2)
    assert rows.shape[1]==13 and np.isfinite(rows).all()
    fold,i,t=rows[:,:3].astype(int).T
    assert np.array_equal(rows[:,:3],np.stack([fold,i,t],1))
    d=t-OCT
    key=np.ravel_multi_index((i,d),(N,DAYS))
    assert np.array_equal(np.sort(key),np.flatnonzero(mask))
    assert np.array_equal(rows[:,3:5],truth[i,d])
    assert all(set(i[fold==k]).issubset(split["test"]) for k,split in enumerate(M["splits"]))
    epsilon=check_sample(rows)
    full=mask[:,:7*BLOCKS]
    count=full.sum(1)
    report=dict(restore=restore,forecast_rebuild_error=epsilon,
                complete_days=int(mask.sum()),kept=int(full.sum()),potential=int(full.size),
                eligible_stations=int((count>0).sum()),min_positive=int(count[count>0].min()),
                station_days=np.quantile(count,[0,.05,.25,.5,.75,.95,1]),not_scored=[M["stations"][c] for c in np.flatnonzero(count==0)],
                eligible_calendar_weeks=(full.reshape(N,BLOCKS,7).any(2).sum(1)),source=sha(BASE/"daily.csv"))
    dense=report["eligible_calendar_weeks"]>=8
    err={}
    for name,j in zip(["base","fit","control","intercept"],[5,7,9,11]):
        abs_=np.zeros_like(truth)
        abs_[i,d]=np.abs(rows[:,j:j+2]-truth[i,d])
        err[name]=abs_[:,:7*BLOCKS].reshape(N,BLOCKS,7,2).sum(2)
    def compare(name,anchor="base"):
        a,b=err[anchor],err[name]
        x,y=a.mean(-1),b.mean(-1)
        r=cluster(x,y)
        r["sides"]=[cluster(a[:,:,q],b[:,:,q]) for q in range(2)]
        r["dense_sensitivity"]=cluster(x[dense],y[dense],CELL[dense])
        r["mae"]=[(v.sum(1)[count>0]/count[count>0]).mean() for v in [x,y]]
        r["folds"]=[]
        for split in M["splits"]:
            test=split["test"]
            r["folds"].append(cluster(x[test],y[test],CELL[test]))
        print(name,anchor,round(r["gain"],4),[round(v,4) for v in r["ci"]],"p",r["p"],"dense",r["dense_sensitivity"]["gain"],
              "folds",[round(a["gain"],2) for a in r["folds"]],flush=True)
        return r
    report.update({name:compare(name) for name in ["fit","control","intercept"]})
    report["over_intercept"]=compare("fit","intercept")
    report["gate"]=dict(gain=report["fit"]["gain"]>=.5,placebo=report["control"]["gain"]<=0.)
    print("days",report["kept"],"stations",report["eligible_stations"],report["station_days"],"verified",epsilon,report["gate"])
    dump(report,"regional")


if __name__=="__main__":
    review()
