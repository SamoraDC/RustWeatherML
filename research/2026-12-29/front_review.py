"""Amendment 49. The reference eligibility is reconstructed without a challenger.
Order matters: verify design, key grid, anchor equality and local output before scoring.
"""
import json,sys
from pathlib import Path
import numpy as np
from scipy.special import ndtr,ndtri
sys.path.insert(0,str(Path(__file__).resolve().parent))
from front_audit import (D,T0,END,VARIANTS,INVENTORY,expected,design,coefficients,
                         geometry,frame,sources)
from bridge_review import read
from front_sources import record
from study import CITIES,TIMES,SCORE,OUT,array,sha,paired
SIZE=(4,END-SCORE,6)
STATIONS=CITIES[:4]
CONTROL=["radial","permuted","old"]
ARMS=["five","local","directed",*CONTROL,"lag3"]
MAIN=("mae","crps")

def values(y,last,m,s,a):
    assert np.isfinite(y+last+m+s+a).all() and s.min()>0
    e=m-y
    z=e/s
    q=2*ndtr(z)-1
    crps=e*q+s*(np.sqrt(2/np.pi)*np.exp(-.5*z*z)-1/np.sqrt(np.pi))
    low=ndtr((a-1-m)/s)
    high=ndtr((m-a-1)/s)
    cold=ndtr((last-3-m)/s)
    obs=y<=last-3
    score=dict(mae=abs(e),crps=crps,mse=e**2,bias=e,hit1=abs(e)<=1,
         cold=(cold-obs)**2,brier_low=(low-(y<a-1))**2,brier_high=(high-(y>a+1))**2,
         decision=crps+.5*((low-(y<a-1))**2+(high-(y>a+1))**2))
    for p in (.8,.95):
        q=ndtri(.5+p/2)
        name=str(round(100*p))
        width=2*q*s
        score["cov"+name]=abs(e)<=q*s
        score["width"+name]=width
        score["score"+name]=width+2/(1-p)*np.maximum(0,abs(e)-q*s)
    return score

def forecast(a):
    f=D/"decisions.csv"
    data=np.genfromtxt(f,delimiter=",",names=True,dtype=float)
    d={k:data[k] for k in data.dtype.names}
    assert all(np.isfinite(x).all() for x in d.values())
    ci,t,h=[d[k].astype(int) for k in ["city","issue","hour"]]
    np.testing.assert_array_equal(np.column_stack([d["city"],d["issue"]+T0,d["issue"]+T0+d["hour"],d["truth"]]),a)
    mask=ci,t-SCORE,h-1
    y=array("obs")[:,:,0]
    np.testing.assert_array_equal(d["last"],y[ci,t-1])
    raw,ok=read("predictions.csv",1)
    assert ok[:4,:SIZE[1]].sum()==len(t) and ok[mask].all()
    for new,old in [("truth","truth"),("j1","anchor"),("five","base"),("five_sd","sbase"),
                    ("local","full"),("local_sd","sfull")]:
        np.testing.assert_array_equal(d[new],raw[old][mask])
    for name in VARIANTS:
        k=name.lower()
        candidate=design("test",name,a)
        np.testing.assert_array_equal(candidate[:,3],d["local"])
        np.testing.assert_array_equal(candidate[:,4],d["local_sd"])
        if name=="Directed":np.testing.assert_array_equal(candidate[:,6],d["paths"])
        b,c,_=coefficients(name)
        np.testing.assert_allclose(d[k],d["local"]+candidate[:,7:25]@b,atol=2e-12,rtol=0)
        np.testing.assert_allclose(d[k+"_sd"],d["local_sd"]*(1+candidate[:,25:]@c),atol=2e-12,rtol=0)
    no=d["paths"]==0
    assert np.array_equal(d["directed"][no],d["local"][no])
    assert np.array_equal(d["directed_sd"][no],d["local_sd"][no])
    return mask,d

def summary(k,mask):
    a=mask[0]
    counts=np.bincount(a,minlength=4)
    assert counts.min()>0
    out={}
    for m,x in k.items():
        avg=np.bincount(a,x,minlength=4)/counts
        out[m]=avg.mean()
        if m=="mse":out["rmse"]=np.sqrt(avg).mean()
    return out

def grid(mask,v):
    x=np.full(SIZE,np.nan)
    x[mask]=v
    return x

def test(mask,a,b):
    x,y=grid(mask,a),grid(mask,b)
    r=paired(x,y)
    assert r["weeks"]==13 and r["kept"]==len(a)
    signs=1.-2.*((np.arange(8192)[:,None]>>np.arange(13))%2)
    sh=signs@r["by_week"]/13
    r["p_sign"]=(sh>=r["gain"]-1e-10).mean()
    r["leave_city"]={k:np.delete(r["by_city"],i).mean() for i,k in enumerate(STATIONS)}
    r["leave_week"]=[paired(np.delete(x,np.s_[i*168:(i+1)*168],axis=1),
                        np.delete(y,np.s_[i*168:(i+1)*168],axis=1),draws=0)["gain"] for i in range(13)]
    r["by_horizon"]=[paired(x[:,:,h],y[:,:,h],draws=0)["gain"] for h in range(6)]
    return r

def deletion(mask,d,baseline):
    # The same physical station may occur at several cities. Remove it everywhere at once.
    vals=np.memmap(D/"delete.f64",dtype="<f8",mode="r").reshape(-1,4)
    ns=INVENTORY["counts"]
    sig,q0=sources("test")
    expected=np.repeat(np.arange(len(d["last"])),np.array(ns)[mask[0]])
    np.testing.assert_array_equal(vals[:,0],expected)
    b,c,_=coefficients("Directed")
    # Check all omitted IDs and independently replay a fixed sixth of the site scenarios.
    for i in range(4):
        ids,_,_=geometry(i,"Directed")
        ss=np.where(mask[0]==i)[0]
        chosen=mask[0][expected]==i
        actual=vals[chosen].reshape(len(ss),len(ids),4)
        np.testing.assert_array_equal(actual[:,:,1],np.broadcast_to(ids,actual.shape[:2]))
        for col,k in enumerate(ids):
            if col%6:continue
            for h in (1,4,6):
                use=mask[2][ss]==h-1
                j=ss[use]
                q=frame(sig,q0,i,"Directed",h,d["issue"][j].astype(int),k)
                pos=d["local"][j]+q[:,1:19]@b
                sd=d["local_sd"][j]*(1+q[:,19:]@c)
                np.testing.assert_allclose(actual[use,col,2:],np.stack([pos,sd],1),rtol=0,atol=2e-10)
    report={}
    def aggregate(arr):return np.bincount(mask[0],arr,minlength=4)
    denom={k:aggregate(baseline[k]) for k in MAIN}
    for k,station in enumerate(INVENTORY["sites"]):
        s=vals[vals[:,1]==k]
        assert len(s)>0
        keys=s[:,0].astype(int)
        assert np.unique(keys).size==len(keys)
        means=d["directed"].copy()
        scale=d["directed_sd"].copy()
        means[keys],scale[keys]=s[:,2:].T
        scores=values(d["truth"],d["last"],means,scale,d["local"])
        shift=means-d["directed"]
        report[station["id"]]=dict(affected_rows=len(keys),changed=int(np.count_nonzero(shift)),
            max_c=float(abs(shift).max()),mean_c=float(abs(shift).mean()),
            gain={m:100*(1-aggregate(scores[m])/denom[m]).mean() for m in MAIN})
    return report

def evaluate():
    for tag in ["fit","test"]:
        checks=json.loads((D/f"{tag}-audit.json").read_text())
        assert len(checks)==(4 if tag=="fit" else 5)
        for k,r in checks.items():
            assert r["sha256"]==sha(D/f"{tag}-{k}.f64") and r["design_error"]<=2e-10
    a=expected("test")
    mask,d=forecast(a)
    losses={k:values(d["truth"],d["last"],d[k],d[k+"_sd"],d["local"]) for k in ARMS}
    summaries={k:summary(v,mask) for k,v in losses.items()}
    total=len(a)
    counts=np.bincount(mask[0])
    support=np.bincount(mask[0],(d["paths"]>0).astype(int))
    common=dict(eligible=total,schedule=int(np.prod(SIZE)),station_counts=counts,supported=support,
        days=SIZE[1]//24,cooling=int((d["truth"]<=d["last"]-3).sum()),
        largest_absolute_shift=abs(d["directed"]-d["local"]).max(),
        mean_absolute_shift=abs(d["directed"]-d["local"]).mean(),data_sha256=sha(D/"decisions.csv"))
    result={}
    for ref,arm in [("five","directed"),("local","directed")]+[(c,"directed") for c in CONTROL]+[
        ("local","lag3")]+[("local",c) for c in CONTROL]:
        result[arm+"_vs_"+ref]={k:test(mask,losses[ref][k],losses[arm][k]) for k in MAIN}
    reject=[]
    def gate(name,condition):
        if not condition:reject.append(name)
    for ref in ("five","local"):
        x,y=summaries[ref],summaries["directed"]
        for k,threshold in zip(MAIN,(1.,.5)):
            q=result["directed_vs_"+ref][k]
            gate(ref+" "+k+" gain",q["gain"]>=threshold)
            gate(ref+" "+k+" interval",q["ci"][0]>0 and q["bootstrap"][0]>0)
            gate(ref+" "+k+" cities",q["better_cities"]>=3)
            gate(ref+" "+k+" weeks",q["better_weeks"]>=9)
        gate(ref+" RMSE",y["rmse"]<=x["rmse"])
        gate(ref+" hit1",y["hit1"]>=x["hit1"])
        gate(ref+" coverage80",abs(y["cov80"]-.8)<=abs(x["cov80"]-.8))
    for k in MAIN:
        for c in CONTROL:gate(c+" "+k,result["directed_vs_"+c][k]["gain"]>0)
        gate("3h lag "+k,result["lag3_vs_local"][k]["gain"]>=0)
        gate("14d lag "+k,result["old_vs_local"][k]["gain"]<result["directed_vs_local"][k]["gain"]/3)
    key=np.argsort(-losses["directed"]["mae"],kind="stable")[:20]
    bad=[dict(city=STATIONS[mask[0][i]],issue=str(TIMES[int(d["issue"][i])]),horizon=int(d["hour"][i]),
              truth=d["truth"][i],base=d["local"][i],new=d["directed"][i]) for i in key]
    remove=deletion(mask,d,losses["local"])
    report=dict(common=common,scores=summaries,comparisons=result,failures=reject,screen=not reject,
                removal=remove,largest_errors=bad)
    def clean(o):
        if isinstance(o,np.ndarray):return o.tolist()
        if isinstance(o,np.generic):return o.item()
        raise TypeError(type(o))
    record(json.loads(json.dumps(report,default=clean,allow_nan=False)),"verdict.json")
    print(common,flush=True)
    for name,arms in result.items():
        print(name,[(k,round(q["gain"],5),q["ci"],q["better_cities"],q["better_weeks"]) for k,q in arms.items()])
    print("failed criteria",reject,flush=True)

if __name__=="__main__":evaluate()
