"""51u. Check each signed contribution against independent formulas.

Use the secant of logit at rank 1/2. Score each feature entering first
and last separately using the protected study's quadrature matrices.
The forecast stage neither loads nor joins observations.
"""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flux_audit import A, CUMULATIVE, H, HOURS, J, NAMES, Panel, START, TEST, array, check, filehash, risks, save

GROUPS = dict(level=[0,3], environment=[3,12], magnitude=[12,15], signed=[15,26])


def quantile(x, profile, m, s):
    density = 1+x@profile
    assert (density>0.).all()
    knots = np.column_stack((np.zeros(len(x)), np.cumsum(density,axis=1)/J))
    i = np.sum(knots[:,1:]<.5,axis=1)
    n = np.arange(len(i))
    v = i/J+(.5-knots[n,i])/density[n,i]
    assert v.min()>0. and v.max()<1.
    # Integrate to v by the clipped length of each cell, with no prefix recursion.
    length = np.clip(v[:,None]-np.arange(J)/J,0.,1./J)
    d = x*(length@profile.T)
    check(v+d.sum(axis=1),.5,1e-10)
    offset = v-.5
    logit = 2*np.arctanh(2*offset)
    factor = np.divide(logit,offset,where=offset!=0.,out=np.full_like(v,4.))
    parts = -(A*s*factor)[:,None]*d
    return m,m+A*s*logit,parts


def loss(x,profile,m,s,y):
    scale,base,_,g=risks(m,s,y)
    def risk(z):
        return base+scale*np.sum(z*(2*g+z@H),axis=1)
    all_z = (x@profile)@CUMULATIVE
    full = risk(all_z)
    pieces = []
    for k in range(x.shape[1]):
        alone = (x[:,k:k+1]*profile[k])@CUMULATIVE
        first = risk(alone)-base
        last = full-risk(all_z-alone)
        pieces.append(.5*(first+last))
    return base,full,np.column_stack(pieces)


def describe(values):
    out={}
    for name,(start,end) in {**GROUPS,"total":[0,26]}.items():
        block = values[:,start:end]
        net = np.sum(block,axis=1)
        out[name] = [float(net.mean()),float(abs(net).mean()),float(np.sum(abs(block),axis=1).mean())]
    for j,name in enumerate(NAMES):
        assert name not in out
        a=values[:,j]
        out[name] = [float(a.mean()),float(abs(a).mean()),float(abs(a).mean())]
    return out


def average(by_city):
    result={}
    for k in by_city[0]:
        mean=np.mean([a[k] for a in by_city],axis=0)
        result[k]=dict(zip(["mean","mean_abs","gross"],mean.tolist()))
    check(sum(result[k]["mean"] for k in GROUPS),result["total"]["mean"],1e-10)
    assert all(v["mean_abs"]<=v["gross"]+1e-10 for v in result.values())
    return result


def run(mode, task):
    panel=Panel(mode)
    base=panel.path
    meta=json.loads((base/"fit.json").read_text())["full"]
    w=panel.profile("full",meta["observations"])
    assert list(NAMES)==meta["schema"] and w.shape==(26,J)
    files=["fit.json","full.flux"]
    score=task=="score"
    if score:
        files+=["software-test.json" if panel.simulated else "verdict.json","thermometer-8760.bin","parts-forecast.json"]
        assert all((base/n).is_file() for n in files)
        before=json.loads((base/"parts-forecast.json").read_text())
        assert all(filehash(base/n)==digest for n,digest in before["hashes"].items())
        truth=panel.targets(HOURS)
    reports=[]
    same=[]
    for extra in (0,1):
        files += [f"input-{HOURS}-{extra}.bin",f"forecast{extra}.bin",f"parts-{task}{extra}.bin"]
        rows=array(base/f"input-{HOURS}-{extra}.bin",(panel.cities,HOURS,3,49))[:,TEST:]
        pts=panel.forecasts(extra)
        z=array(base/f"parts-{task}{extra}.bin",(panel.cities,HOURS-TEST,3,32))
        assert (z[:,:,:,0]==np.arange(panel.cities)[:,None,None]).all()
        assert (z[:,:,:,1]==START+np.arange(TEST,HOURS)[None,:,None]).all()
        assert (z[:,:,:,2]==[1,2,3]).all()
        if score:
            files.append(f"scores{extra}.bin")
            scored=panel.scores(extra)
        stats=[]
        by_lead=[[],[],[]]
        checks=[]
        counts=[]
        for i in range(panel.cities):
            raw=rows[i].reshape(-1,49)
            result=z[i].reshape(-1,32)
            check(raw[:,:3],result[:,:3],0.)
            ok=np.repeat(np.isfinite(truth[i,TEST:]),3) if score else np.ones(len(raw),bool)
            assert np.isnan(result[~ok,3:]).all() and np.isfinite(result[ok,3:]).all()
            x,m,s=raw[ok,23:],raw[ok,21],raw[ok,22]
            if score:
                y=np.repeat(truth[i,TEST:],3)[ok]
                p,f,t=loss(x,w,m,s,y)
                check(scored[i,...,0,1].reshape(-1),result[:,3],1e-8)
                check(scored[i,...,1,1].reshape(-1),result[:,4],0.)
            else:
                p,f,t=quantile(x,w,m,s)
                check(pts[i,...,1,0].reshape(-1),result[:,4],0.)
            compare=result[ok]
            checks.append([check(p,compare[:,3],1e-8),check(f,compare[:,4],1e-8),
                           check(t,compare[:,6:],1e-8),check(f-p,t.sum(axis=1),1e-8),
                           check(compare[:,5],0.,1e-8)])
            stats.append(describe(t))
            counts.append(len(t))
            for j in range(3):
                by_lead[j].append(describe(t[raw[ok,2]==j+1]))
        same.append(z[panel.lags==24])
        reports.append(dict(extra=extra,n=sum(counts),city_counts=counts,all=average(stats),
                            leads=[average(group) for group in by_lead],by_city=stats,
                            max_error=np.max(checks,axis=0).tolist()))
        print(mode,task,extra,sum(counts),reports[-1]["all"]["total"],max(reports[-1]["max_error"]))
    check(same[0],same[1],0.)
    result=dict(mode=mode,task=task,groups=GROUPS,features=NAMES,results=reports,
                hashes={file:filehash(base/file) for file in files})
    save(base/f"parts-{task}.json",result)


if __name__=="__main__":
    assert __debug__ and len(sys.argv)==3 and sys.argv[1] in ("separated","simulated")
    assert sys.argv[2] in ("forecast","score")
    run(*sys.argv[1:])
