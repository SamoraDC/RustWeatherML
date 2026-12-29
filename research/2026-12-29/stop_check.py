"""51x. Independent dense calculation of stopping-error limits, with fixed weights.
Read artificial weather or the already verified open run only. No model fit.
"""
from pathlib import Path
import json
import math
import subprocess
import sys
import tempfile

import numpy as np
from scipy.linalg import cholesky, solve_triangular

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from flux_audit import Panel, FIT, HOURS, TEST, START, J, H, CUMULATIVE, risks, filehash
from measure import normal_losses
from verdict_check import R35, R48, pin, read_table, REF

EXE=R35/"stop51"/"measure"
LEVELS=("all","br","24h","48h","72h")
PRECISION=1e-6

def pins():
    root=R48/"h51"
    for stage,files in {
        "prepare":["input-5568-0.bin","thermometer-5568.bin"],
        "fit":["fit.json","full.flux","full.gradient","audit-fit.json"],
        "forecast":["input-8760-0.bin","forecast0.bin","audit-forecast.json"],
        "verify":["thermometer-8760.bin","scores0.bin","audit-verify.json"],
        "verdict":["verdict.json"],"recheck":["verdict-second.json"],"gaps":["gap-check.json"],
    }.items():
        for f in files:pin(root/f,"h51-"+stage)
    pin(R48/"lagged.csv","replay-r48")
    pin(EXE,"stopping-method")
    a=json.loads((root/"verdict.json").read_text())
    b=json.loads((root/"verdict-second.json").read_text())
    assert b["mode"]=="separated" and sorted(a["decision_gate"]["failed"])==b["decision"]["failed"]
    assert b["decision"]["criteria"]==40 and not b["decision"]["release"]
    return a["primary"]["crps"]


def reference(panel,inputs,target):
    n=panel.cities
    a=np.empty((n,HOURS-TEST,3,6),dtype="<f8")
    a[...,0]=np.arange(n)[:,None,None]
    a[...,1]=(START+np.arange(TEST,HOURS))[None,:,None]
    a[...,2]=[1,2,3]
    a[...,3]=target[:,:,None]
    if panel.simulated:
        a[...,4:]=inputs[...,21:23] # fixed Gaussian pilot on artificial rows
    else:
        typed=read_table(R48/"lagged.csv",REF,"f4")
        np.testing.assert_array_equal(typed["truth"],a[...,3])
        a[...,4]=typed["published"]
        a[...,5]=typed["published_spread"]
    assert np.isfinite(a[...,4:]).all() and a[...,5].min()>0.
    return a

def geometry(inputs,y,profiles):
    # Independent per-case derivatives via Gaussian quadrature. The Rust
    # implementation instead integrates analytically, then compresses the rows.
    grads=[]; grams=[]; scores=[]
    for row,truth in zip(inputs,y,strict=True):
        finite=np.isfinite(truth)
        assert finite.any()
        city=row[finite]
        scores_by_city=[]; grad=[]; gram=[]
        for lead in range(3):
            c=city[:,lead]
            x=c[:,23:]
            scale,base,_,ell=risks(c[:,21],c[:,22],truth[finite])
            z=x@profiles@CUMULATIVE
            hz=z@H
            scores_by_city.append(np.sum(base+scale*np.sum(z*(2*ell+hz),axis=1)))
            grad.append(2*x.T@((scale[:,None])*(ell+hz)))
            gram.append(x.T@(scale[:,None]*x))
        scores.append(scores_by_city); grads.append(grad);grams.append(gram)
    return np.array(scores),np.array(grads),np.array(grams)


def reduce_terms(moments,ref_tot,cities,lead):
    s,d,g=moments
    w=np.zeros_like(ref_tot,dtype=float)
    w[:cities, (slice(None) if not lead else lead-1)]=1.
    w[:cities]/=cities*np.sum(w[:cities]*ref_tot[:cities],axis=1,keepdims=True)
    def weighted(q):return np.einsum("ij,ij...->...",w,q)
    return weighted(s),weighted(d),np.kron(weighted(g),H)


def training(panel,rows,value,gap,gradient):
    data=panel.inputs(FIT,0)
    y=panel.targets(FIT)
    ok=np.isfinite(y)
    assert rows==3*ok.sum()
    a=panel.profile("full",rows)
    s,g,q=reduce_terms(geometry(data,y,a),np.repeat(ok.sum(axis=1)[:,None],3,axis=1),panel.cities,0)
    diff=np.diff(np.eye(J),axis=0)
    r=.001*J*np.kron(np.eye(len(a)),diff@diff.T)
    v=(a@CUMULATIVE).ravel()
    grad=g.ravel()+2*r@v
    recorded=json.loads((panel.path/"fit.json").read_text())["full"]
    expected=np.array(json.loads((panel.path/"full.gradient").read_text()))
    assert expected.shape==a.shape
    assert abs(value-(s+v@r@v))<1e-9 and abs(value-recorded["objective"])<1e-9
    assert abs(gap-recorded["gap"])<1e-9
    np.testing.assert_allclose(grad.reshape(g.shape),-J*np.diff(expected,axis=1),rtol=0.,atol=1e-9)
    err=float(np.max(np.abs(grad-gradient.ravel())))
    assert err<1e-9
    # Use the archived upper gap without recomputing it from the Rust output.
    return a,grad,q+r,recorded["gap"],err


def dense(q,r,g,h,delta,sign,k):
    a=2.**k
    m=2*a*q+sign*r
    assert np.isfinite(m).all() and np.max(abs(m-m.T))<1e-12
    try:L=cholesky((m+m.T)*.5,lower=True)
    except np.linalg.LinAlgError:return None
    assert np.min(np.diag(L))**2>1e-12*np.max(abs(np.diag(m)))
    # Independently reorder the entire system by feature before factoring.
    v,b=solve_triangular(L,np.stack([g,h],axis=1),lower=True).T
    den=v@v
    u=sign*b+a*v
    mu=max(0.,(u@v-2*delta)/den) if den else 0.
    def f(w):
        z=sign*b+(a-w)*v
        return w*delta+z@z/4
    value=f(mu)
    assert np.isfinite(value) and value>=0
    assert all(value<=f(w)+1e-12 for w in [0.,mu+.5,max(0.,mu-.5)])
    return value,mu


def parse(raw):
    lines=iter(raw.splitlines())
    train,rows,value,gap=next(lines).split()
    assert train=="train"
    profile=np.empty((26,J-1))
    for j in range(J-1):
        for i in range(26):
            tag,k,b,v=next(lines).split()
            assert tag=="training_gradient" and (int(k),int(b))==(i,j)
            profile[i,j]=float(v)
    groups={};certs={}
    for line in lines:
        tag,idx,*items=line.split()
        i=int(idx)
        if tag=="group":
            assert i==len(groups) and len(items)==2
            groups[i]=int(items[0]),float(items[1])
        else:
            assert tag=="certificate"
            s,k,t,mu=items
            key=i,int(s),int(k)
            assert i in groups and key not in certs
            t,mu=float(t),float(mu)
            assert math.isfinite(t) and t>=0 and math.isfinite(mu) and mu>=0
            certs[key]=t,mu
    assert len(groups)==5
    return (int(rows),float(value),float(gap),profile),groups,certs


def run(mode):
    assert __debug__ and mode in ("simulated","separated")
    trial=mode=="separated"
    original=pins() if trial else None
    panel=Panel(mode)
    folder=panel.path if trial else EXE.parent
    result_path=folder/"stopping.json"
    log=folder/"stopping.txt"
    assert not result_path.exists() and not log.exists()
    inputs=panel.inputs(HOURS,0)[:,TEST:]
    y=panel.targets(HOURS)[:,TEST:]
    anchor=reference(panel,inputs,y)
    with tempfile.TemporaryDirectory(dir=EXE.parent) as tmp:
        p=Path(tmp)/"reference.bin"
        anchor.tofile(p)
        basehash=filehash(p)
        raw=subprocess.check_output([EXE,mode,p]).decode("ascii")
    with log.open("x") as f:f.write(raw)
    fit,groups,probes=parse(raw)
    a,g,q,gap,err=training(panel,*fit)
    moments=geometry(inputs,y,a)
    b=normal_losses(anchor[...,4],anchor[...,5],anchor[...,3],anchor[...,4])["crps"]
    old=np.nansum(b,axis=1)
    assert (old>0).all()
    forecast=panel.scores(0)[...,1,1] # full model, CRPS
    np.testing.assert_array_equal(np.isfinite(forecast),np.isfinite(b))
    np.testing.assert_allclose(moments[0],np.nansum(forecast,axis=1),rtol=0.,atol=2e-8)
    result={};checks=0;max_error=0.;max_mu=0.;accepted=len(probes)
    sub=4 if trial else 1
    names=LEVELS if trial else ("all","first","24h","48h","72h")
    for idx,(label,(n,d)) in enumerate(zip(names,[(panel.cities,0),(sub,0)]+[(panel.cities,j) for j in range(1,4)],strict=True)):
        rows,current=groups[idx]
        v,derivative,r=reduce_terms(moments,old,n,d)
        h=derivative.ravel()
        assert rows==np.isfinite(y[:n]).sum()*(1 if d else 3)
        assert abs(current-100*(1-v))<PRECISION
        if trial:
            archived=(original["lead"][d-1]["all"] if d else original[label])["gain"]
            assert abs(current-archived)<PRECISION
        side={}
        for sign in [-1,1]:
            bounds=[]
            for k in range(-6,9):
                measured=dense(q,r,g,h,gap,sign,k)
                key=(idx,sign,k)
                assert (key in probes)==(measured is not None),(key,measured)
                if measured is None:continue
                t,mu=probes.pop(key)
                max_error=max(max_error,100*abs(t-measured[0]))
                max_mu=max(max_mu,abs(mu-measured[1])/(1+mu))
                assert max_error<PRECISION and max_mu<1e-6
                bounds.append((100*t,k,mu))
                checks+=1
            side[sign]=min(bounds)
        lo=current-side[-1][0]-PRECISION
        hi=current+side[1][0]+PRECISION
        assert lo<=current<=hi
        if idx==0:
            message="excludes" if hi<.5 else "guarantees" if lo>=.5 else "unclear"
        else:
            message="excludes" if hi<=0 else "guarantees" if lo>0 else "unclear"
        result[label]=dict(rows=rows,stopped=current,low=lo,high=hi,
                           threshold=.5 if idx==0 else 0.,reading=message,
                           negative=side[-1],positive=side[1])
    assert not probes and checks==accepted and max_error<PRECISION
    evidence=dict(mode=mode,certificates=checks,skipped=150-checks,train_gradient_error=err,
                  max_error_pp=max_error,max_mu_relative=max_mu,delta=gap,expansion_pp=PRECISION,
                  training_count=fit[0],comparison=result,
                  reference_sha256=basehash,program=filehash(EXE),source=filehash(log),
                  model=filehash(panel.path/"full.flux"),release=False)
    with result_path.open("x") as f:
        json.dump(evidence,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    print(mode,checks,max_error,err,flush=True)
    for label,v in result.items():print(label,v["low"],v["stopped"],v["high"],v["reading"])

if __name__=="__main__":run(sys.argv[1])
