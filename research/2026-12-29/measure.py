"""Scores for forecasts aligned by station, UTC verification hour and nominal lead.
All descriptive scores weight stations equally. Intervals report proper interval loss too.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from scipy.special import ndtr,ndtri
from study import CITIES,paired,regions


def normal_losses(m,s,y,reference):
    assert m.shape==s.shape==y.shape==reference.shape
    good=np.isfinite(m)&np.isfinite(s)&np.isfinite(y)&np.isfinite(reference)
    assert (s[good]>0.).all()
    e=np.where(good,m-y,np.nan)
    u=e/s
    crps=e*(2.*ndtr(u)-1.)+s*(np.sqrt(2./np.pi)*np.exp(-0.5*u*u)-1./np.sqrt(np.pi))
    lo=ndtr((reference-1.-m)/s)
    hi=ndtr((m-reference-1.)/s)
    brier_low=(lo-(y<reference-1.))**2
    brier_high=(hi-(y>reference+1.))**2
    decision=crps+.5*(brier_low+brier_high)
    return dict(mae=np.abs(e),crps=crps,decision=decision)


def avg(z,good):
    count=good.reshape(len(z),-1).sum(1)
    total=np.where(good,z,0.).reshape(len(z),-1).sum(1)
    return total[count>0]/count[count>0]


def metrics(m,y,s=None,mask=None,q80=None):
    assert m.shape==y.shape
    keep=np.isfinite(m)&np.isfinite(y)
    if s is not None:
        assert s.shape==y.shape
        keep&=np.isfinite(s)&(s>0)
    if mask is not None:keep&=mask
    assert keep.any()
    f=lambda z:float(avg(z,keep).mean())
    e=m-y
    out=dict(pairs=int(keep.sum()),cities=int(keep.reshape(len(y),-1).any(1).sum()),mae=f(abs(e)),bias=f(e),
             within_half=f(abs(e)<=.5),within_one=f(abs(e)<=1.),within_two=f(abs(e)<=2.),
             rmse=np.sqrt(avg(e*e,keep)).mean(),p95=float(np.quantile(abs(e[keep]),.95)),
             p99=float(np.quantile(abs(e[keep]),.99)),worst=float(np.max(abs(e[keep]))))
    if s is not None:
        out["crps"]=f(normal_losses(m,s,y,m)["crps"])
        for level in (80,95):
            alpha=(100-level)*.01
            width=s*(ndtri(1.-alpha/2) if q80 is None or level!=80 else np.asarray(q80))
            out["p"+str(level)]=dict(coverage=f(abs(e)<=width),width=f(2.*width),
                                     score=f(2*width+2/alpha*np.maximum(abs(e)-width,0.)))
    return out


def reliability(m,s,y,reference,ok):
    keep=ok&np.isfinite(m+s+reference+y)
    stats={}
    for name,fore,events in (("cold",ndtr((reference-1.-m)/s),y<reference-1.),
                             ("warm",ndtr((m-reference-1.)/s),y>reference+1.)):
        a=fore[keep]
        b=events[keep].astype(float)
        bins=np.minimum((10*a).astype(int),9)
        cells=[]
        for j in range(10):
            select=bins==j
            if select.any():
                cells.append([j,int(select.sum()),float(a[select].mean()),float(b[select].mean())])
        stats[name]=dict(brier=float(((a-b)**2).mean()),forecast=a.mean(),observed=b.mean(),
                         abs_gap=sum(n*abs(x-y) for j,n,x,y in cells)/len(a),bins=cells)
    return stats


def pair_details(a,b,times):
    assert a.shape==b.shape and a.shape[0]==len(CITIES) and a.shape[1]==len(times) and len(times)%168==0
    base=regions(a,b)
    base["leads"]=[regions(a[:,:,k],b[:,:,k]) for k in range(a.shape[2])]
    base["fortnights"]=regions(a,b,width=336)
    base["without_oslo"]=paired(a[np.arange(14)!=8],b[np.arange(14)!=8])
    native=times.astype('datetime64[h]').astype(int)%6==0
    base["native"]=regions(a[:,native],b[:,native],width=28)
    base["months"]={}
    months=times.astype("datetime64[M]")
    for m in np.unique(months):
        live=months==m
        x,y=a[:,live],b[:,live]
        mask=np.isfinite(x)&np.isfinite(y)
        ref=avg(x,mask)
        cand=avg(y,mask)
        base["months"][str(m)]=dict(gain=100*(1-cand/ref).mean(),stations=len(ref),
                                     rows=int(mask.sum()),base=ref.mean(),trial=cand.mean())
    base["without_one"]=np.array([(base["all"]["by_city"].sum()-v)/13 for v in base["all"]["by_city"]])
    return base


def worst_days(m,ref,y,times):
    # One maximum per UTC day and a separate mean error over paired rows.
    days=times.astype('datetime64[D]')
    details=[]
    for d in np.unique(days):
        hours=np.flatnonzero(days==d)
        delta=np.abs(m[:,hours]-y[:,hours])
        paired=np.isfinite(delta)&np.isfinite(ref[:,hours])
        if not paired.any():continue
        site,t,l=np.unravel_index(np.nanargmax(np.where(paired,delta,np.nan)),delta.shape)
        j=hours[t]
        details.append(dict(day=str(d),station=CITIES[site],time=str(times[j]),lead=int(l)+1,
                            absolute=float(delta[site,t,l]),estimate=float(m[site,j,l]),observed=float(y[site,j,l]),
                            comparator=float(ref[site,j,l]),average=float(delta[paired].mean())))
    return sorted(details,key=lambda row:-row["absolute"])[:20]
