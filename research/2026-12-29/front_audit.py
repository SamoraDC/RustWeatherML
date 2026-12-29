"""Independent, vectorized replay of field features, clocks and optimization certificates."""
import json,sys,math
from pathlib import Path
import numpy as np
from scipy.special import ndtr
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import OUT,TIMES,SCORE,TRAIN,CITIES,array,sha
from front_sources import TARGETS,immutable,record
from bridge_review import read

D=OUT/"h49"
T0=int(TIMES[0].astype(int))
START=84*24
END=SCORE+13*168
PREFIX=31*24
HOURS=365*24
VARIANTS=("Directed","Radial","Permuted","Old","Lag3")
COLUMNS=7+18+12
INVENTORY=json.loads((D/"inventory.json").read_text())
assert TRAIN==235*24 and SCORE==242*24 and END==333*24
assert (D/"peers.json").exists() and sha(D/"peers.f32")==json.loads((D/"peers.json").read_text())["panel"]

def delayed(x,n):
    assert n>0
    return np.concatenate((np.full(x.shape[:-1]+(n,),np.nan),x[...,:-n]),axis=-1)

def signal(t):
    step=t-delayed(t,3)
    total=np.zeros_like(step)
    count=np.zeros(t.shape,int)
    for k in reversed(range(1,15)):
        old=delayed(step,k*24)
        total+=np.nan_to_num(old)
        count+=np.isfinite(old)
    q=np.clip((step-total/np.maximum(count,1))/6,-1.,1.)
    q[count<7]=np.nan
    q[:,:14*24+3]=np.nan
    return q

def geometry(city,mode):
    meta=[(i,q)for i,q in enumerate(INVENTORY["sites"]) if city in q["targets"]]
    ids=np.array([i for i,_ in meta],int)
    lat,lon=np.deg2rad(TARGETS[city])
    a,b=np.deg2rad([(q["lat"],q["lon"]) for _,q in meta]).T
    # Independent via oriented projection of unit vectors onto east/north tangent bases.
    dot=np.cos(a)*np.cos(b-lon)*np.cos(lat)+np.sin(lat)*np.sin(a)
    east=np.cos(a)*np.sin(b-lon)
    north=np.cos(lat)*np.sin(a)-np.sin(lat)*np.cos(a)*np.cos(b-lon)
    length=np.arctan2(np.hypot(east,north),dot)*6371
    theta=np.arctan2(north,east)
    assert len(ids)==INVENTORY["counts"][city] and ((length>=15)&(length<=200)).all()
    if mode=="Permuted":
        order=np.argsort([((1000+int(i))*0x9e3779b97f4a7c15)%(1<<64) for i in ids])
        theta[order]=theta[np.roll(order,-1)]
    return ids,length,theta

def frame(q,q0,city,mode,h,issue,deleted=None):
    ids,d,theta=geometry(city,mode)
    lag=3 if mode=="Lag3" else 2
    offset=14*24 if mode=="Old" else 0
    H=len(issue)
    active=np.zeros(H,int)
    xx=np.zeros((3,H,6))
    zz=np.zeros((3,H,4))
    j=issue+PREFIX
    hist=j-1
    for k,v in enumerate((12.,24.,48.)):
        strength=np.ones(H)
        first=np.zeros(H)
        count=1 if mode=="Radial" else 12
        for ang in np.arange(count)*np.pi/6:
            along,across=(d,np.zeros_like(d)) if mode=="Radial" else (d*np.cos(theta-ang),d*np.sin(theta-ang))
            travel=np.floor(along/v+.5).astype(int)
            use=(travel>=h+lag)&(travel<=16)
            if deleted is not None:use&=ids!=deleted
            if use.sum()<2:continue
            delay=travel[use]+offset
            assert (delay>=h+lag).all()
            u=(np.exp(-.5*(across[use]/60)**2)/(1+d[use]/100))[:,None]
            sidx=ids[use]
            # Work over only the time interval supporting selected cases.
            begin=j.min()-12
            stop=(j.max()+h+1)
            times=np.arange(begin,stop)
            t=times[None,:]-delay[:,None]
            assert t.min()>=0 and t.max()<HOURS
            change=q[sidx[:,None],t]
            ok=np.isfinite(change)
            mass=np.sum(ok*u,axis=0)
            enough=ok.sum(0)>=2
            avg=np.sum(u*np.nan_to_num(change),0)/(1+mass)
            latest=hist-begin
            future=j+h-begin
            take=enough[future]
            A=avg[future]
            M=mass[future]/(1+mass[future])
            old=avg[latest]
            gain=np.zeros(H)
            total=np.ones(H)
            for p in range(12):
                y=q0[city,hist-p]
                good=np.isfinite(y)&enough[latest-p]
                factor=2**(-p/4)
                gain+=np.where(good,(y*y-(y-avg[latest-p])**2)*factor,0)
                total+=good*factor
            gain=np.clip(gain/total,-.5,.5)
            delta=np.where(enough[latest],.5*(A-old),0)
            local=q0[city,hist]
            contrast=np.where(np.isfinite(local),.5*(A-M*local),0)
            w=take*np.exp(6*gain)*(12//count)
            active+=take*(12//count)
            strength+=w
            first+=w*A
            xx[k]+=w[:,None]*np.stack((A.clip(max=0),A.clip(min=0),delta,contrast,
                                        A*(h-1)/5,A*np.maximum(0,2*gain)),axis=1)
            zz[k]+=w[:,None]*np.stack((abs(A),A**2,abs(delta),abs(contrast)),axis=1)
        xx[k]/=strength[:,None]
        zz[k]/=strength[:,None]
        zz[k,:,1]=np.sqrt(np.maximum(0,zz[k,:,1]-(first/strength)**2))
    return np.column_stack([active,*xx,*zz])

def expected(base):
    keep=[]
    spans=[(84,140),(140,196),(196,235)] if base=="fit" else [(242,333)]
    y=array("obs")[:4,:,0]
    for left,right in spans:
        city,ii,h=np.indices((4,(right-left)*24,6)).reshape(3,-1)
        issue=ii+left*24
        target=issue+h+1
        ok=np.isfinite(y[city,issue-1]+y[city,target])
        if base=="fit":ok&=target<TRAIN
        keep.append(np.column_stack((city[ok],issue[ok]+T0,target[ok]+T0,y[city[ok],target[ok]])))
    x=np.concatenate(keep,0)
    assert np.unique(x[:,:3],axis=0).shape[0]==len(x)
    return x

def design(base,variant,expected_keys):
    src=D/f"{base}-{variant}.f64"
    a=np.fromfile(src,"<f8").reshape(-1,COLUMNS)
    assert np.isfinite(a).all() and (a[:,4]>0).all()
    np.testing.assert_array_equal(a[:,[0,1,2,5]],expected_keys)
    assert np.max(abs(a[:,7:]))<=1 and np.min(a[:,25:])>=0 and np.max(a[:,6])<=36
    assert not np.any(a[a[:,6]==0,7:])
    return a

def coefficients(mode):
    if mode=="Lag3":mode="Directed"
    j=json.loads((D/f"model-{mode}.json").read_text())
    assert j["variant"]==mode
    b,c=np.array(j["location"]),np.array(j["spread"])
    assert (b>=0).all() and b.sum()<=2.5+1e-12 and abs(c).sum()<=0.35+1e-12
    raw=(D/f"model-{mode}.bin").read_bytes()
    assert raw[:8]==b"FTRANS01" and tuple(raw[8:10])==(1,VARIANTS.index(mode))
    assert int.from_bytes(raw[10:18],"little",signed=True)==T0+TRAIN
    np.testing.assert_array_equal(np.frombuffer(raw,dtype="<f8",offset=18),np.r_[b,c])
    return b,c,j

def objective(a,b,c):
    city,t,u,m,s,y=a[:,:6].T
    x=a[:,7:25]
    z=a[:,25:]
    q=(city*6+u-t-1).astype(int)
    hist=np.bincount(q)
    assert hist.shape==(24,) and hist.min()>0
    w=1/24/hist[q]
    err=m+x@b-y
    spread=s*(1+z@c)
    r=err/spread
    g=2*ndtr(r)-1
    k=np.sqrt(2/np.pi)*np.exp(-r*r/2)-np.pi**-.5
    crps=err*g+spread*k
    rounded=np.where(abs(err)>.5,abs(err),.25+err**2)
    value=w@(.5*crps+.4*rounded+.05*err**2)+.001*(b@b+c@c)
    gm=w*(.5*g+.4*np.clip(2*err,-1,1)+.1*err)
    gs=w*.5*k*s
    u=gm@x+.002*b
    v=gs@z+.002*c
    gap=b@u+c@v-2.5*min(0,u.min())+.35*np.max(abs(v))
    return value,gap

def sources(base):
    # Pre-fit audit cannot access response-period observations in these arrays.
    stop=TRAIN if base=="fit" else END+6
    peers=np.memmap(D/"peers.f32",dtype="<f4",mode="r",shape=(51,HOURS))
    q=signal(peers[:,:PREFIX+stop].astype(float))
    q0=np.pad(signal(array("obs")[:4,:stop,0].astype(float)),((0,0),(PREFIX,0)),constant_values=np.nan)
    return q,q0

def audit(base):
    assert base in ("fit","test")
    keys=expected(base)
    q,q0=sources(base)
    ref=None
    report={}
    for variant in (VARIANTS[:4] if base=="fit" else VARIANTS):
        a=design(base,variant,keys)
        if ref is None:ref=a[:,:6]
        np.testing.assert_array_equal(ref,a[:,:6])
        city,issue,valid=a[:,:3].astype(int).T
        difference=0.
        for i in range(4):
            for h in range(1,7):
                mask=(city==i)&(valid-issue==h)
                expected_x=frame(q,q0,i,variant,h,issue[mask]-T0)
                np.testing.assert_array_equal(expected_x[:,0],a[mask,6])
                difference=max(difference,float(abs(expected_x-a[mask,6:]).max()))
        print(base,variant,len(a),"max feature error",difference,flush=True)
        assert difference<=2e-10
        b,c,meta=coefficients(variant)
        r=dict(rows=len(a),design_error=difference,sha256=sha(D/f"{base}-{variant}.f64"))
        if base=="fit":
            loss,gap=objective(a,b,c)
            start=objective(a,0*b,0*c)[0]
            np.testing.assert_allclose([loss,gap,start],[meta["loss"],meta["gap"],meta["loss0"]],atol=2e-11,rtol=0)
            assert gap>=-1e-11 and loss<=start
            r.update(loss=loss,gap=gap,initial=start)
        report[variant]=r
    record(report,f"{base}-audit.json")

if __name__=="__main__":audit(sys.argv[1])
