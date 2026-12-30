"""Independent audit of H51's isolated files. No fitting, ranking or hyperparameter choices.

Reconstruct the meteorology transformations, verify the byte format, and use
Gauss-Legendre quadrature instead of the fitted program's log primitives.
Work one city at a time. No searching for archives or use of pickled data.
"""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np
from scipy.integrate import quad
from scipy.special import expit, logit, xlogy

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "data/cache"
DATA = CACHE / "pesquisa/dados/explora_ms"
FIT, TEST, HOURS = 232*24, 239*24, 365*24
START = int(np.datetime64("2025-02-01T00", "h").astype(np.int64))
OFFSET = 366*24
NAMES = ("constant lead lead2 uncertainty dispersion incomplete stretch cloud "
         "shortwave calm dry missing_physics abs_teacher abs_members abs_analog "
         "teacher members analog skew aifs teacher_lead teacher_dispersion "
         "teacher_cloud teacher_shortwave members_dry analog_calm").split()
WIDTHS = dict(full=26, static=3, magnitude=15, old=26, residual=26)
ARMS = ["logistic", *WIDTHS]
CITIES = ("sao_paulo rio_de_janeiro sao_jose_dos_campos campinas new_york "
          "los_angeles london berlin oslo tokyo shanghai chongqing nanjing dubai").split()
A = np.sqrt(3)/np.pi
J = 20
KNOTS = np.linspace(0,1,J+1)
PRIMITIVE = xlogy(KNOTS,KNOTS) + xlogy(1-KNOTS,1-KNOTS)
CUMULATIVE = np.triu(np.ones((J,J-1))) / J
P = np.array([.5,.025,.1,.9,.975])


def filehash(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(out,obj):
    line = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n"
    if out.exists():
        assert out.read_text() == line, f"refusing to change {out}"
    else:
        with out.open("x") as f:
            f.write(line)


def check(x,y,tol=1e-10):
    x,y = np.broadcast_arrays(x,y)
    assert np.array_equal(np.isnan(x), np.isnan(y))
    assert not np.isinf(x).any() and not np.isinf(y).any()
    d = float(np.nanmax(np.abs(x-y), initial=0.))
    assert d <= tol, (d,tol)
    return d


def array(p,shape):
    assert p.stat().st_size == math.prod(shape)*8 and not p.is_symlink()
    return np.memmap(p,mode="r",dtype="<f8",shape=shape)


def model(path,arm,n):
    b=path.read_bytes()
    tag,clock,j,k,count,cut=struct.unpack_from("<8sBBBQq",b)
    assert (tag,clock,j,k,count,cut)==(b"PRBFLX01",1,20,WIDTHS[arm],n,START+FIT+24)
    names=[]
    profiles=[]
    pos=27
    for _ in range(k):
        size=b[pos]
        names.append(b[pos+1:pos+size+1].decode("ascii"))
        pos += 1+size
        profiles.append(struct.unpack_from("<20d",b,pos))
        pos += 160
    assert pos==len(b) and names==NAMES[:k]
    a=np.array(profiles)
    assert np.max(abs(a.sum(axis=1)))<1e-10
    assert np.max(abs(a),axis=1).sum()<=.9+1e-10
    return a


class Panel:
    def __init__(self,mode):
        assert mode in ("simulated","separated")
        self.simulated=mode=="simulated"
        self.path=CACHE/("r35/h51-demo" if self.simulated else "r48/h51")
        self.cities=2 if self.simulated else 14
        self.lags=np.ones(self.cities,dtype=int)
        self.lags[1 if self.simulated else 8]=24
        if not self.simulated:
            meta=json.loads((DATA/"meta.json").read_text())
            assert meta["inicio"]=="2024-02-01" and meta["fim"]=="2026-01-31"
            assert meta["cidades"]==CITIES and meta["obs"][0]=="temp"
            assert meta["modelos"][2]=="icon_seamless" and meta["modelos"][6]=="ecmwf_aifs025_single"

    def source(self,name,hours):
        assert not self.simulated and name in ("T","I_dew","I_ws","I_rad","I_cloud","obs")
        a=np.load(DATA/(name+".npy"),mmap_mode="r", allow_pickle=False)
        key=(10,) if name=="obs" else (3,7 if name=="T" else 1)
        assert a.dtype==np.dtype("<f4") and a.shape==(14,17544,*key)
        return a[:,OFFSET:OFFSET+hours]

    def inputs(self,hours,extra):
        a=array(self.path/f"input-{hours}-{extra}.bin",(self.cities,hours,3,49))
        assert (a[...,0]==np.arange(self.cities)[:,None,None]).all()
        assert (a[...,1]==(START+np.arange(hours))[None,:,None]).all()
        assert (a[...,2]==[1,2,3]).all()
        assert (a[...,3]==np.minimum(self.lags+extra,24)[:,None,None]).all()
        assert np.isfinite(a[...,:9]).all() and np.isfinite(a[...,20:]).all()
        assert np.max(abs(a[...,23:]))<=1. and np.min(a[...,5])>0
        assert not np.isinf(a).any()
        if not self.simulated:
            check(a[...,9:16], self.source("T",hours),0.)
            for k,name in enumerate(["I_dew","I_cloud","I_ws","I_rad"]):
                src=self.source(name,hours)[...,0]
                if k==2:
                    src=src*np.float32(3.6)
                check(a[...,16+k],src,0.)
        return a

    def targets(self,hours):
        y=array(self.path/f"thermometer-{hours}.bin",(self.cities,hours,3))
        assert (y[...,0]==np.arange(self.cities)[:,None]).all()
        assert (y[...,1]==(START+np.arange(hours))[None,:]).all()
        assert not np.isinf(y).any()
        if not self.simulated:
            check(y[...,2],self.source("obs",hours)[...,0],0.)
        return y[...,2]

    def profile(self,arm,n):
        return model(self.path/(arm+".flux"),arm,n)

    def forecasts(self,extra):
        return array(self.path/f"forecast{extra}.bin",(self.cities,HOURS-TEST,3,6,27))

    def scores(self,extra):
        return array(self.path/f"scores{extra}.bin",(self.cities,HOURS-TEST,3,6,2))


def check_features(city):
    """Recompute all 26 features from primitive outputs and raw NWP inputs."""
    a=city.reshape(-1,49)
    l=a[:,2]-2
    n,sd,shift,stretch,t=a[:,4:9].T
    trust=np.array([1.31,1.16,1.18],dtype=np.float32)[a[:,2].astype(int)-1]
    own=(n.astype("f") + trust*sd.astype("f")*shift.astype("f")).astype(float)
    center=(2*own+t)/3
    s=np.clip(sd*stretch,.2,10.)
    pilot=check(a[:,20:23],np.column_stack((own,center,s)),1e-12)
    members=a[:,9:16]
    b=np.nanmean(members,axis=1)
    d=np.nanstd(members,axis=1)
    m=np.isnan(members).mean(axis=1)
    skew=np.nanmean((members-b[:,None])**3,axis=1)/(2*(d+.25)**3)
    dew,cloud,wind,rad=a[:,16:20].T
    speed=np.where(wind>=0,wind/3.6,np.nan)
    weather=np.array([cloud/50-1,rad/400-1,(4-speed)/(4+speed),
                      (members[:,2]-dew-6)/6])
    missing=np.isnan(weather).mean(axis=0)
    c,r,w,g=np.nan_to_num(weather).clip(-1,1)
    v=(d-s)/(d+s)
    ta,mb,e=np.asarray([(t-own)/s,(b-own)/(2*s),(own-n)/s]).clip(-1,1)
    f=np.nan_to_num((members[:,6]-b)/(2*s))
    x=np.column_stack((l*0+1,l,l*l,(s-1.2)/(s+1.2),v,m,(s-sd)/(s+sd),
                       c,r,w,g,missing,abs(ta),abs(mb),abs(e),
                       ta,mb,e,skew,f,ta*l,ta*v,ta*c,ta*r,mb*g,e*w)).clip(-1,1)
    return max(pilot,check(a[:,23:],x,1e-11))

# Integrate in rank with an independent quadrature rule. The logistic base
# removes both tail singularities. Each linear tent touches only two cells.
GX,GW=np.polynomial.legendre.leggauss(16)
UNIT=(GX+1)/2
WEIGHT=GW/2
H=np.zeros((J-1,J-1))
G0=np.zeros(J-1)
SEGMENTS=[]
for j in range(J):
    u=(j+UNIT)/J
    w=WEIGHT/(J*u*(1-u))
    tent=np.maximum(0,1-abs(J*u[:,None]-np.arange(1,J)[None,:]))
    H += (tent*w[:,None]).T@tent
    G0 += ((u-1)*w)@tent
    SEGMENTS.append(w@tent)
EDGE=G0[None,:]+np.vstack((np.zeros(J-1),np.cumsum(SEGMENTS,axis=0)))
assert np.linalg.eigvalsh(H)[0]>0


def linear(y_rank):
    j=np.minimum((y_rank*J).astype(int),J-1)
    out=EDGE[j].copy()
    length=y_rank-j/J
    # Partial cell [j/J, v]. Use local coordinates to cancel outer poles.
    h=length[:,None]*UNIT
    u=j[:,None]/J+h
    w=WEIGHT*length[:,None]
    ii=np.arange(len(j))
    left=j>0
    right=j<J-1
    if left.any():
        # A falling tent touching 1 equals J(1-u).
        take=left & (j==J-1)
        out[take,-1]+=np.sum((J*w[take])/u[take],axis=1)
        take=left & right
        z=u[take]
        out[ii[take],j[take]-1]+=np.sum(w[take]*(1-J*h[take])/(z*(1-z)),axis=1)
    if right.any():
        take=j==0
        out[take,0]+=np.sum(J*w[take]/(1-u[take]),axis=1)
        take=left & right
        z=u[take]
        out[ii[take],j[take]]+=np.sum(w[take]*J*h[take]/(z*(1-z)),axis=1)
    return out


def risks(m,s,y):
    a=A*s
    r=(y-m)/a
    base=a*(np.logaddexp(0,r)+np.logaddexp(0,-r)-1)
    v=expit(r)
    return a,base,v,linear(v)


def predictors(panel,arm,training):
    x=panel[...,23:23+WIDTHS[arm]].copy()
    if arm=="old":
        x[:,:,3:]=np.roll(x[:,:,3:],31*24,axis=0)
    return x if training else x[TEST:]


def outcomes(panel,y,arm):
    ans=np.broadcast_to(y[:,None], (FIT,3)).copy()
    if arm=="residual":
        # Independent rotation among days having a thermometer reading.
        m,s=panel[...,21],panel[...,22]
        z=(ans-m)/s
        for h in range(24):
            t=np.flatnonzero(np.isfinite(y[h::24]))*24+h
            ans[t]=m[t]+s[t]*np.roll(z[t],31,axis=0)
    return ans


def audit_fit(panel):
    src=panel.inputs(FIT,0)
    y=panel.targets(FIT)
    n=3*int(np.isfinite(y).sum())
    report=json.loads((panel.path/"fit.json").read_text())
    assert set(report)==set(WIDTHS)
    out=dict(eligible=n,planned=3*y.size,feature_error=max(check_features(c) for c in src),models={})
    # Rebuild the loss and its gradient at each fitted vector by summing
    # individual scores. No compressed covariance used in the fit is read.
    for name in WIDTHS:
        r=report[name]
        a=panel.profile(name,n)
        assert r["observations"]==n and r["schema"]==NAMES[:len(a)]
        assert r["steps"]<=512 and (r["steps"]==512 or r["gap"]<=1e-8)
        assert abs(r["weight"]-3*panel.cities)<1e-8
        assert r["active"]==np.any(a!=0,axis=1).sum()
        budget=np.max(abs(a),axis=1).sum()
        assert abs(r["budget"]-budget)<1e-10
        grad=np.zeros_like(a)
        initial=score=0.
        for city,c in enumerate(src):
            yo=outcomes(c,y[city],name)
            ok=np.isfinite(yo)
            assert ok.sum()==3*np.isfinite(y[city]).sum()
            w=1/(panel.cities*ok.sum())
            x=predictors(c,name,True)[ok]
            scale,base,_,g=risks(c[...,21][ok],c[...,22][ok],yo[ok])
            z=x@a@CUMULATIVE
            adjusted=base + scale*np.sum(z*(2*g+z@H),axis=1)
            assert np.min(adjusted)>0
            initial+=w*base.sum()
            score+=w*adjusted.sum()
            grad+=2*w*x.T@((g+z@H)*scale[:,None])@CUMULATIVE.T
        grad+=.002/J*a
        value=score+.001/J*np.sum(a*a)
        dgradient=check(grad,np.array(json.loads((panel.path/(name+".gradient")).read_text())),1e-8)
        # Support function of a centered cube via the L1 distance to any median.
        support=.9*np.amax(np.abs(grad-np.median(grad,axis=1)[:,None]).sum(axis=1))
        gap=np.sum(grad*a)+support
        diff=check(np.array([initial,score,value,gap]),np.array([r[k] for k in ("initial","crps","objective","gap")]),1e-8)
        assert -1e-10<=gap and value<=initial+1e-10
        out["models"][name]=dict(risk_and_gap_error=diff,gradient_error=dgradient,steps=r["steps"],
            objective=float(value),gap=float(gap),budget=float(budget),active=r["active"],
            sha256=filehash(panel.path/(name+".flux")))
    return out


def cdf(u,d,cumulative):
    i=np.minimum((u*J).astype(int),J-1)
    n=np.arange(len(u))
    return cumulative[n,i] + (u-i/J)*d[n,i]


def distribution(m,s,x,a):
    d=1.+x@a
    n=np.arange(len(x))
    assert d.min()>=.1-1e-10 and d.max()<=1.9+1e-10
    cumulative=np.column_stack((np.zeros(len(x)),np.cumsum(d,axis=1)/J))
    assert np.max(abs(cumulative[:,-1]-1))<1e-10
    scale=A*s
    def quantile(p):
        i=np.sum(cumulative[:,1:]<p,axis=1)
        rank=i/J+(p-cumulative[n,i])/d[n,i]
        return m+scale*logit(rank)
    median,l95,l80,h80,h95=map(quantile,P)
    mean=m+scale*(d@np.diff(PRIMITIVE))
    p=cdf(expit((median+1-m)/scale),d,cumulative)-cdf(expit((median-1-m)/scale),d,cumulative)
    return np.column_stack((median,mean,l95,l80,h80,h95,p)),d,cumulative


def physical(m,s,y,d):
    # Direct temperature-domain integral over the entire real line.
    a=A*s
    y=float(y)
    edges=np.r_[-np.inf,np.sort(np.r_[m+a*logit(KNOTS[1:-1]),y]),np.inf]
    prefix=np.r_[0,d.cumsum()/J]
    def square(t):
        u=expit((t-m)/a)
        i=min(int(J*u),J-1)
        g=prefix[i]+d[i]*(u-i/J)
        return (g-float(t>=y))**2
    return sum(quad(square,l,h,epsabs=1e-11,epsrel=1e-11,limit=100)[0]
               for l,h in zip(edges[:-1],edges[1:]) if l<h)

def audit_trial(panel,extra,scores):
    """Arithmetic for every row regardless of labels. Verification is a later step."""
    src=panel.inputs(HOURS,extra)
    if extra==0:
        a=panel.inputs(FIT,0)
        assert np.array_equal(a,src[:,:FIT],equal_nan=True)
    declared=json.loads((panel.path/"fit.json").read_text())
    n=declared["full"]["observations"]
    profiles={"logistic":np.zeros((1,20))}
    profiles.update({name:panel.profile(name,n) for name in WIDTHS})
    raw=panel.forecasts(extra)
    truth=panel.targets(HOURS) if scores else None
    results=panel.scores(extra) if scores else None
    errors=dict(features=0.,temperature=0.,probability=0.,density=0.)
    if scores:
        errors.update(pit=0.,crps=0.,quadrature=0.)
        check(truth[:,:FIT],panel.targets(FIT),0.)
    n_physical=0
    missing=0
    for city,inputs in enumerate(src):
        errors["features"]=max(errors["features"],check_features(inputs))
        points=inputs[TEST:].reshape(-1,49)
        m,s=points[:,21:23].T
        if scores:
            y=np.repeat(truth[city,TEST:],3)
            ok=np.isfinite(y)
            missing+=int((~ok).sum())
            scale,base,rank,g=risks(m[ok],s[ok],y[ok])
        for k,(name,a) in enumerate(profiles.items()):
            x=(np.ones((len(points),1)) if name=="logistic" else
               predictors(inputs,name,False).reshape(-1,len(a)))
            prediction,d,cumulative=distribution(m,s,x,a)
            ref=raw[city,:,:,k,:].reshape(-1,27)
            assert np.isfinite(ref).all()
            errors["temperature"]=max(errors["temperature"],check(ref[:,:6],prediction[:,:6],1e-8))
            errors["probability"]=max(errors["probability"],check(ref[:,6],prediction[:,6],1e-9))
            errors["density"]=max(errors["density"],check(ref[:,7:],d,1e-10))
            assert (np.diff(ref[:,[2,3,0,4,5]],axis=1)>0.).all()
            if not scores:
                continue
            z=cumulative[ok,1:-1]-KNOTS[1:-1]
            pit=cdf(rank,d[ok],cumulative[ok])
            crps=base+scale*np.sum(z*(2*g+z@H),axis=1)
            actual=results[city,:,:,k,:].reshape(-1,2)
            assert np.isnan(actual[~ok]).all() and np.isfinite(actual[ok]).all()
            errors["pit"]=max(errors["pit"],check(actual[ok,0],pit,1e-9))
            errors["crps"]=max(errors["crps"],check(actual[ok,1],crps,1e-8))
            if name=="full":
                # Equal city coverage. At least 70 checks per lag.
                eligible=np.flatnonzero(ok)
                picks=eligible[np.linspace(0,len(eligible)-1,math.ceil(70/panel.cities),dtype=int)]
                for i in picks:
                    numeric=physical(m[i],s[i],y[i],d[i])
                    errors["quadrature"]=max(errors["quadrature"],check(numeric,actual[i,1],1e-8))
                    n_physical+=1
    out=dict(max_errors=errors,forecasts=raw.size//27,planned=raw.size//(6*27),extra=extra,
             forecast_sha256=filehash(panel.path/f"forecast{extra}.bin"))
    if scores:
        assert n_physical>=64
        out.update(quadratures=n_physical,missing_thermometer=missing,
                   scores_sha256=filehash(panel.path/f"scores{extra}.bin"))
    return out


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("checks require enabled assertions")
    mode,action=sys.argv[1:]
    assert action in ("fit","forecast","verify")
    dataset=Panel(mode)
    if action=="fit":
        record=audit_fit(dataset)
    else:
        record=[audit_trial(dataset,delay,action=="verify") for delay in range(2)]
    print(json.dumps(record,allow_nan=False))
    save(dataset.path/f"audit-{action}.json",record)
