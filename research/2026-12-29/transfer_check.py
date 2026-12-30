"""51y. Post hoc cost decomposition on the already rejected law. No tuning."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from stop_check import pins, pin, reference, geometry, reduce_terms, Panel, R35, HOURS, TEST, FIT, J, CUMULATIVE, filehash
from flux_audit import NAMES
from measure import normal_losses

BIN=R35/"stop51"/"transfer"
IDX=NAMES.index("aifs")
assert IDX==19 and len(NAMES)==26

def prepare(panel,path,a,windows):
    with path.open("xb") as fp:
        a.astype("<f8").tofile(fp)
        for c,y,ref in windows:
            for i in range(panel.cities):
                row=np.empty((len(c[i]),3,36),dtype="<f8")
                row[...,:4]=c[i,:,:,:4]
                row[...,4]=y[i,:,None]
                row[...,5:7]=ref[i,...,4:] if ref is not None else np.nan
                row[...,7:9]=c[i,:,:,21:23]
                row[...,9]=c[i,:,:,15]
                row[...,10:]=c[i,:,:,23:]
                row.tofile(fp)

def corr(x,y,ok):
    sizes=ok.sum(axis=(1,2))
    n=int((sizes>0).sum())
    if n==0:return None
    w=np.broadcast_to(1/(n*np.maximum(1,sizes))[:,None,None],x.shape)[ok]
    assert abs(w.sum()-1)<1e-10
    a=x[ok]-x[ok]@w
    b=y[ok]-y[ok]@w
    u,v=a**2@w,b**2@w
    if min(u,v)<=1e-14:return None
    return float((a*b)@w/np.sqrt(u*v))

def check(mode):
    assert __debug__ and mode in ("simulated","separated")
    real=mode=="separated"
    panel=Panel(mode)
    if real:
        gate=pins()
        for name,manifest in [("stopping.json","h51-stopping"),("parts-score.json","h51-contribution"),
                              ("parts-forecast.json","h51-parts")]:pin(panel.path/name,manifest)
        pin(BIN,"transfer-cost-method")
    train=panel.inputs(FIT,0); y=panel.targets(FIT)
    xt=panel.inputs(HOURS,0)[:,TEST:]; yt=panel.targets(HOURS)[:,TEST:]
    baseline=reference(panel,xt,yt)
    weights=panel.profile("full",3*int(np.isfinite(y).sum()))
    windows=[(train,y,None),(xt,yt,baseline)]
    out=panel.path if real else BIN.parent
    log=out/"cost.txt"; result=out/"cost.json"
    assert not log.exists() and not result.exists()
    with tempfile.TemporaryDirectory(dir=BIN.parent) as d:
        path=Path(d)/"records.bin"
        prepare(panel,path,weights,windows)
        keys=filehash(path)
        with path.open("rb") as f:
            capture=subprocess.check_output([BIN,mode],stdin=f)
    with log.open("xb") as f:f.write(capture)
    entries=iter(capture.decode("ascii").splitlines())
    measures={}
    errors=[]
    fit=json.loads((panel.path/"fit.json").read_text())["full"]
    for label,(inputs,target,base) in zip(("train","open"),windows,strict=True):
        c=panel.cities
        row=next(entries).split()
        assert row[:2]==["stage",label] and len(row)==10
        nc,nk=map(int,row[2:4])
        r={k:(None if s=="NA" else float(s)) for k,s in zip(
            ["coverage","magnitude","all","available","stations","base"],row[4:],strict=True)}
        col=np.empty((26,2))
        for j in range(len(col)):
            ident,k,x,z=next(entries).split()
            assert ident=="part" and int(k)==j
            col[j]=[float(x),float(z)]
        aifs=inputs[...,15]
        x=inputs[...,23+IDX]
        ok=np.broadcast_to(np.isfinite(target[...,None]),x.shape)
        yes=ok & np.isfinite(aifs)
        assert np.all(x[~np.isfinite(aifs)]==0.)
        assert nc==ok.sum() and nk==yes.sum()
        assert r["stations"]==np.sum(yes.sum(axis=(1,2))>0)
        def wavg(q):return float(np.nanmean(np.where(ok,q,np.nan),axis=(1,2)).mean())
        assert abs(r["coverage"]-wavg(yes))<1e-10 and abs(r["magnitude"]-wavg(abs(x)))<1e-10
        for key,which in [("all",ok),("available",yes)]:
            value=corr(x,target[...,None]-inputs[...,21],which)
            if value is None:assert r[key] is None
            else:assert abs(value-r[key])<1e-9
        z=weights@CUMULATIVE
        stats=geometry(inputs,target,weights)
        def accounting(den):
            value,grad,R=reduce_terms(stats,den,c,0)
            quad=z*((R@z.ravel()).reshape(z.shape))
            linear=z*grad-2*quad
            return value,np.stack([linear.sum(axis=1),quad.sum(axis=1)],axis=1)
        now,own=accounting(ok.sum(axis=1))
        errors.append(float(np.max(abs(own-col))))
        L,Q=col.sum(axis=0)
        assert Q>0. and abs(r["base"]+L+Q-now)<1e-8
        r.update(rows=nc,known=nk,linear=float(L),quadratic=float(Q),score=float(now),net=float(L+Q),
                 parts={k:dict(linear=x,quadratic=y,net=x+y) for k,(x,y) in zip(NAMES,col,strict=True)})
        measures[label]=r
        if label=="train":
            assert abs(fit["initial"]-r["base"])<1e-8 and abs(fit["crps"]-now)<1e-8
            archived=np.array(json.loads((panel.path/"full.gradient").read_text()))
            expected=((archived-.002/J*weights)*weights).sum(axis=1)
            errors.append(float(max(abs(expected-col[:,0]-2*col[:,1]))))
        else:
            parts=json.loads((panel.path/"parts-score.json").read_text())["results"][0]["all"]
            errors.append(float(max(abs(col.sum(axis=1)-[parts[k]["mean"] for k in NAMES]))))
            original=panel.scores(0)
            assert abs(wavg(original[...,0,1])-r["base"])<1e-8
            assert abs(wavg(original[...,1,1])-now)<1e-8
            ratios=next(entries).split()
            assert ratios[0]=="ratio"
            b,l,q,bound=map(float,ratios[1:])
            raw=normal_losses(base[...,4],base[...,5],base[...,3],base[...,4])["crps"]
            relative,t=accounting(np.nansum(raw,axis=1))
            assert abs(relative-b-l-q)<1e-8 and q>0
            assert np.max(abs(t.sum(axis=0)-[l,q]))<1e-8
            present=100*(1-relative)
            if real:assert abs(present-gate["all"]["gain"])<1e-6
            alt=100*(1-(relative-t.sum())+min(0.,t[:,0].sum())**2/(4*t[:,1].sum()))
            assert abs(alt-bound)<1e-6 and present<=bound+1e-6
            assert next(entries,None) is None
    assert max(errors)<1e-8
    outcome=dict(mode=mode,stages=measures,mean_ratio=dict(base=b,linear=l,quadratic=q,
                 gain_percent=present,ceiling_percent=bound,ceiling_check=abs(alt-bound)),
                 source=keys,program=filehash(BIN),weights=filehash(panel.path/"full.flux"),
                 raw=filehash(log),max_error=max(errors),post_hoc=True,release=False)
    with result.open("x") as f:
        json.dump(outcome,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    for label,s in measures.items():
        print(label, {k:v for k,v in s.items() if k!="parts"})
        print("AIFS",s["parts"]["aifs"])
    print("bound",outcome["mean_ratio"],max(errors))

if __name__=="__main__":check(sys.argv[1])
