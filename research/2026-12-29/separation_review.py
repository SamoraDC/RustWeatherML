"""Independent NumPy replay of the new Rust teaching set. Compare every encoded slot.
No fitting or inference by the Rust implementation is imported. All data come from
the isolated open panels. The only reviewed archive is fixed by name and shape.
"""
from pathlib import Path
import json,sys,warnings
import numpy as np
from scipy.signal import lfilter
from numpy.lib.stride_tricks import sliding_window_view
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import OUT,DATA,META,sha,dump

POOL=DATA.parent/"explora_pool"
SOURCE=OUT/"separated-pool.bin"
BASE=np.datetime64("2024-02-01T00")
H=int((np.datetime64("2025-09-19T00")-BASE)/np.timedelta64(1,"h"))
CUT=int((np.datetime64("2025-01-23T00")-BASE)/np.timedelta64(1,"h"))
XY=np.array([[-23.627,-22.910,-23.229,-23.007,40.779,33.938,51.505,52.381,59.942,35.553,31.209,29.718,31.739,25.254],
    [-46.655,-43.163,-45.861,-47.135,-73.9692,-118.387,0.055,13.531,10.720,139.781,121.337,106.639,118.863,55.366]])
DAY=BASE+np.arange(H).astype("timedelta64[h]")
DOY=1+(DAY.astype("datetime64[D]")-DAY.astype("datetime64[Y]").astype("datetime64[D]")).astype(int)
SLOTS=H//3
WARM=14*24

def array(name,sites,stop=H):
    path=POOL/(name+".npy")
    assert not path.is_symlink() and name in ["Z_"+q for q in ("T","RH","G","U","V","P","PR","C","SR","CAPE")]+["obs"]
    x=np.load(path,allow_pickle=False,mmap_mode="r")
    assert x.shape==(618,17544,10 if name=="obs" else 1 if name in ("Z_SR","Z_CAPE") else 7)
    assert 0<stop<=H and x.dtype==np.dtype("<f4")
    return x[sites,:stop]

def unit(lat,lon):
    c,s=np.cos,np.sin
    a,b=np.deg2rad(lat),np.deg2rad(lon)
    return np.stack([c(a)*c(b),c(a)*s(b),s(a)],axis=1)

def selection(meta):
    # Same inventory as the open arrays, independently computed distances, train-only rule.
    j=json.loads((POOL/"pool.json").read_text())
    points=json.loads((POOL/"pontos.json").read_text())
    streams=["ecmwf_ifs025","ncep_gfs013","dwd_icon","cmc_gem_gdps","jma_gsm",
             "meteofrance_arpege_world025","ecmwf_aifs025_single"]
    assert points["modelos"]==streams==meta["separation"]["sources"]
    assert META["modelos"][:7]==["ecmwf_ifs025","gfs_seamless","icon_seamless","gem_seamless",
                            "jma_seamless","meteofrance_seamless","ecmwf_aifs025_single"]
    assert points["pontos"]==j["nomes"] and len(set(j["nomes"]))==618
    for k in ("lat","lon","elev"): assert j[k]==points[k]
    lat,lon=np.array(j["lat"]),np.array(j["lon"])
    closest=6371*np.arccos(np.clip(unit(lat,lon)@unit(*XY).T,-1,1)).min(1)
    far=np.where(closest>150)[0]
    reports=np.zeros(618,dtype=int)
    for k in range(0,len(far),25):
        ix=far[k:k+25]
        reports[ix]=np.isfinite(array("obs",ix,CUT)[:,:,0]).sum(1)
    active=np.flatnonzero(reports>=CUT/2)
    s=meta["separation"]["sites"]
    assert np.array_equal([a["index"] for a in s],active)
    assert np.array_equal([a["reports"] for a in s],reports[active])
    assert np.array_equal([a["phase"] for a in s],active%3)
    for r,k in zip(s,active):
        assert (r["id"],r["lat"],r["lon"])==(j["nomes"][k],lat[k],lon[k])
    np.testing.assert_allclose([a["km"] for a in s],closest[active],rtol=0,atol=1e-6)
    # Only here compare with the discarded, full-period filter.
    old=np.flatnonzero(np.asarray(j["usa"]) & (closest>150))
    pick=lambda x:[j["nomes"][i] for i in sorted(x)]
    return active,lat,lon,dict(original=618,far=len(far),prefix_selection=len(active),old=len(old),
        min_separation_km=closest[active].min(),included=pick(set(active)-set(old)),
        excluded=pick(set(old)-set(active)),full_history_flags=int(sum(j["usa"])))

def avg(x,need=1):
    n=np.isfinite(x).sum(-1)
    return np.where(n>=need,np.nansum(x,-1,dtype=np.float64)/np.maximum(n,1),np.nan).astype("f")

def past(x,t):
    return np.pad(x[:,:-t],((0,0),(t,0)),constant_values=np.nan)

def window(x,k=24,n=12):
    # A difference of prefix sums, independent of a reverse rolling sum.
    def total(z):
        a=np.pad(np.cumsum(z,axis=1,dtype=np.float64),((0,0),(1,0)))
        return a[:,1:]-a[:,np.maximum(np.arange(1,z.shape[1]+1)-k,0)]
    den=total(np.isfinite(x))
    return np.where(den>=n,total(np.nan_to_num(x))/np.maximum(den,1),np.nan).astype("f")

def memory(y,half):
    ratio=2**(-1/half)
    def kernel(x):
        support=x.reshape(len(x),-1,24)
        day=lfilter([1.],[1.,-ratio],support,axis=1).reshape(x.shape)
        hour=lfilter([1.],[1.,-ratio**(1/24)],x,axis=1)
        # A full additional day of latency discounts the phase-specific evidence.
        return (ratio*(past(day,48)+.5*past(day,49)+.5*ratio*past(day,71)),past(hour,48))
    a,b=kernel(np.nan_to_num(y).astype(float))
    n,m=kernel(np.isfinite(y).astype(float))
    pooled=b/(m+48)
    return ((a+3*pooled)/(n+3)).astype("f"),pooled.astype("f")

def batch(ix,lat,lon):
    get=lambda name:array("Z_"+name,ix)
    t=get("T")
    mean=avg(t)
    y=array("obs",ix)[:,:,0]-mean
    z=[v-mean for v in np.moveaxis(t,2,0)]
    z.extend([np.sqrt(avg(np.square(t-mean[...,None]))),np.nanmax(t,-1)-np.nanmin(t,-1)])
    for half in (3,12,40):z.extend(memory(y,half))
    z.extend([memory(abs(y),20)[0],past(window(y,24,8),48)])
    solar=((np.arange(H)[None,:]%24+lon[ix,None]/15)%24).astype("f")
    season=((DOY[None,:]+(lat[ix,None]<0)*182.6)/365.25).astype("f")
    angle=solar*np.float32(2*np.pi)/24
    annual=season*np.float32(2*np.pi)
    z.extend([np.sin(angle),np.cos(angle),np.sin(2*angle),np.cos(2*angle),
              np.sin(annual),np.cos(annual),solar])
    db=mean-past(mean,24)
    z.extend([mean,db,mean-past(mean,3),mean,db])
    # Keep the physical variables as reported. In particular avoid the Rust conversion
    # of U/V to speed and bearing and back, and of humidity to dew point and back.
    icon=t[:,:,2]
    rh=np.clip(get("RH")[:,:,2],1,100)
    gamma=np.log(rh/100)+17.625*icon/(243.04+icon)
    dew=243.04*gamma/(17.625-gamma)
    rh=np.where(np.isfinite(icon),rh,np.nan)
    clouds=get("C")
    sun=get("SR")[:,:,0]
    u,v=get("U")[:,:,2],get("V")[:,:,2]
    good=np.isfinite(u+v)
    u,v=np.where(good,u,np.nan),np.where(good,v,np.nan)
    speed=np.hypot(u,v)
    pres=get("PR")[:,:,2]
    fields=[icon-dew,clouds[:,:,2],sun,pres,speed,u,v,get("G")[:,:,2]]
    z.extend(fields)
    for val in fields+[mean]:
        z.append(val-avg(np.stack([past(val,24*i) for i in range(1,15)],-1),3))
    z.extend([pres-past(pres,24),window(sun,6,1),get("CAPE")[:,:,0],clouds[:,:,1]])
    rain=avg(np.clip(get("P")[:,:,:6],0,60))
    cover=avg(np.clip(clouds[:,:,1:3],0,100)/100)
    w=sliding_window_view(np.pad(mean,((0,0),(23,0)),constant_values=np.nan),24,axis=1)
    z.extend([window(mean),np.nanmax(w,axis=2),np.nanmin(w,axis=2),window(sun),window(cover),
        window(speed),window(rh),window(rain)*24,window(rain,72,36)*72])
    assert len(z)==59
    hours=(np.arange(0,H,3)[None,:]+ix[:,None]%3)
    sel=np.arange(len(ix))[:,None],hours
    expected=np.isfinite(y[sel]) & (hours>=WARM)
    return np.stack([a[sel] for a in z],-1),y[sel],hours,expected

def audit():
    assert H==596*24 and CUT==357*24
    with SOURCE.open("rb") as f: head=f.readline()
    meta=json.loads(head)
    assert meta["first"]=="2024-02-01" and meta["days"]*24==H
    assert meta["separation"]["guard_hours"]==48 and meta["separation"]["fit_hours"]==CUT
    ix,lat,lon,selection_info=selection(meta)
    n=len(ix)
    assert n==meta["stations"]
    assert len(meta["inputs"])==len(set(meta["inputs"]))==59
    columns=json.loads((DATA.parent/"linhas_pool/cru_temp_plain_p3/nomes.json").read_text())
    assert meta["inputs"]==columns
    body=np.memmap(SOURCE,dtype="<i2",mode="r",offset=len(head))
    assert body.size==n*SLOTS*60
    encoded=body[:n*SLOTS*59].reshape(n,SLOTS,59)
    targets=body[n*SLOTS*59:].reshape(n,SLOTS)
    mu=np.asarray(meta["mean"],"f")
    sd=np.asarray(meta["scale"],"f")
    assert [columns[j] for j in np.flatnonzero(~np.isfinite(mu+sd))]==["d_ecmwf_aifs025_single"]
    assert np.array_equal(np.isnan(mu),np.isnan(sd)) and np.all(sd[np.isfinite(sd)]>0)
    cnt=np.zeros(60,dtype=np.int64)
    total=np.zeros(60)
    squared=np.zeros(60)
    biggest=np.zeros(59,int)
    mismatches=np.zeros(59,int)
    total_mask=0
    worst=0.
    clipped=0
    for i in range(0,n,8):
        sl=slice(i,i+8)
        x,y,hour,ok=batch(ix[sl],lat,lon)
        assert np.array_equal(targets[sl]!=-32768,ok)
        total_mask+=ok.sum()
        valid=ok & (hour<CUT)
        v=np.column_stack((x[valid],y[valid])).astype(float)
        cnt+=np.isfinite(v).sum(0)
        total+=np.nansum(v,0)
        squared+=np.nansum(v*v,0)
        truth=np.clip(y[ok]/meta["unit"],-32.767,32.767)
        clipped+=(abs(y[ok]/meta["unit"])>32.767).sum()
        worst=max(worst,float(abs(targets[sl][ok].astype(float)*.001-truth).max(initial=0)))
        # All 59 features, including zeros at every slot where the label was masked.
        q=np.rint(1000*np.nan_to_num(np.clip((x-mu)/sd,-5,5))).astype(np.int16)
        q[~ok]=0
        err=abs(q.astype(np.int32)-encoded[sl])
        biggest=np.maximum(biggest,err.max((0,1)))
        mismatches+=(err>0).sum((0,1))
        if i%80==0: print(i,n,total_mask,worst,biggest.max(),flush=True)
    assert total_mask==meta["separation"]["labels"]
    assert cnt[-1]==meta["separation"]["training_rows"]
    measured=total/np.maximum(cnt,1)
    scales=np.sqrt(np.maximum(0,squared/np.maximum(cnt,1)-measured**2))
    assert np.array_equal(cnt[:-1]==0,np.isnan(sd))
    deviation=abs(measured[:-1]-mu)
    delta=abs(scales[:-1]+1e-6-sd)
    bad=lambda x:{k:float(d) for k,d in zip(columns,x) if np.isfinite(d) and d>0}
    result=dict(sha256=sha(SOURCE),selection=selection_info,slots=n*SLOTS,mask=total_mask,
        prefix=cnt[-1],clipped=clipped,max_label_error=worst,sd_unit=meta["unit"],
        independent_sd=scales[-1],features=n*SLOTS*59,shifted=mismatches.sum(),
        by_name_shifted=bad(mismatches),max_thousandths=bad(biggest),
        diff_means=bad(deviation),diff_scales=bad(delta))
    print(selection_info,"labels",total_mask,"max",worst,"unit",scales[-1],
          "features displaced",mismatches.sum(),"max",biggest.max(),"sd",np.nanmax(delta),flush=True)
    assert worst<=.0011 and abs(meta["unit"]-scales[-1])<1e-9
    assert biggest.max()<=1 and np.nanmax(deviation)<1.e-4 and np.nanmax(delta)<1.e-4
    dump(result,"separation-audit")

if __name__=="__main__":
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="All-NaN slice encountered")
        audit()
