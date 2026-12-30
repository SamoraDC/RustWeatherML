"""Cross-check the complete H51 threshold diagram by empirical CDFs.

Only this audit program builds thermometer and reference files. Forecasts
have no label or selection column. The audit never trains a model.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtri

sys.path.insert(0,str(Path(__file__).resolve().parent))
from flux_audit import Panel, ARMS, HOURS, TEST, START, filehash

A = np.array([1,4,20,36,39],dtype=int)
K = np.array([1.,1.25,2.,5.])
EPS = 1e-10
NZ = HOURS-TEST
assert __debug__ and NZ == 18*168
assert START + TEST == int(np.datetime64('2025-09-28T00','h').astype(int))


def save(path,data):
    if path.is_symlink():
        raise ValueError("unexpected symlink")
    if path.exists():
        assert path.read_bytes()==data,path
    else:
        with path.open("xb") as f:
            f.write(data)


def block(shape,fields):
    t=np.empty(shape,dtype=[("city","<u8"),("hour","<i8")]+fields)
    t["city"]=np.arange(shape[0])[:,None]
    t["hour"]=START+TEST+np.arange(NZ)
    return t


def fixed(panel):
    y=panel.targets(HOURS)[:,TEST:]
    if panel.simulated:
        # No weather, all data are synthetic. Use the saved logistic
        # pilot's location and SD as Gaussian parameters only for testing.
        inputs=panel.inputs(HOURS,0)[:,TEST:]
        m,s=inputs[...,21],inputs[...,22]
        source=panel.path/("input-%d-0.bin"%HOURS)
    else:
        from native_tables import regular, FIELDS, TEST as date
        source=panel.path.parent/"lagged.csv"
        raw=regular(source,date,FIELDS,True)
        np.testing.assert_array_equal(raw["truth"],np.broadcast_to(y[...,None],raw["truth"].shape))
        m,s=raw["published"],raw["published_spread"]
    assert np.isfinite(m).all() and np.isfinite(s).all() and (s>0).all()
    table=block((panel.cities,NZ),[("y","<f8"),("params","<f8",(3,2))])
    assert table.dtype.itemsize==9*8 and y.shape==table.shape
    table["y"]=y
    table["params"][...,0]=m
    table["params"][...,1]=s
    return table,source


def contender(panel):
    checks=json.loads((panel.path/"audit-verify.json").read_text())[0]
    f=panel.path/"forecast0.bin"
    assert checks["forecast_sha256"]==filehash(f)
    q=panel.forecasts(0)[...,ARMS.index("full"),:]
    selected=q[...,[2,3,0,4,5]]
    assert np.isfinite(selected).all() and (np.diff(selected,axis=-1)>=0).all()
    table=block((panel.cities,NZ),[("values","<f8",(3,5))])
    assert table.dtype.itemsize==17*8
    table["values"]=selected
    return table,f


def build(panel,write):
    targets,source=fixed(panel)
    t=panel.path/"decision-targets.bin"
    c=panel.path/"decision-candidate.bin"
    ts=b"RWMDT001"+targets.tobytes()
    if write: save(t,ts)
    assert t.read_bytes()==ts
    candidate,raw=contender(panel)
    cs=b"RWMDC001"+candidate.tobytes()
    if write: save(c,cs)
    assert c.read_bytes()==cs
    sources={p.name:filehash(p) for p in (t,c,source,raw,panel.path/f"thermometer-{HOURS}.bin")}
    m,s=targets["params"].transpose(3,0,1,2)
    z80,z95=ndtri([.9,.975])
    quantiles=m[...,None]+s[...,None]*np.array([-z95,-z80,0.,z80,z95])
    assert np.isfinite(quantiles).all()
    return targets["y"],quantiles,candidate["values"],sources


class Audit:
    def __init__(self):
        self.biggest=0.
        self.comparisons=0
        self.boundaries=0

    def check(self,a,b):
        a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
        assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
        err=float(np.max(np.abs(a-b)))
        assert err<=EPS,(err,a,b)
        self.biggest=max(err,self.biggest)
        self.comparisons+=a.size

    def area(self,r,expected):
        self.check([r[n] for n in ("reference","candidate","favorable","adverse")],expected)

    def diagram(self,y,q,p,k,r):
        # For fixed forecasts and any t, the elementary loss times 40 is
        # (40-k) * count(y<=t) + k * count(q<=t) - 40 * count(max(y,q)<=t).
        # This is independent of the Rust boundary-change algorithm.
        knots=np.unique(np.concatenate((y,q,p)))
        t,dx=knots[:-1],np.diff(knots)
        n=len(y)
        self.boundaries+=len(t)
        counts=lambda v:np.searchsorted(np.sort(v),t,side="right")
        cy=counts(y)
        def cost(x):
            return (40-k)*cy+k*counts(x)-40*counts(np.maximum(x,y))
        left,right=cost(q),cost(p)
        assert (left>=0).all() and (right>=0).all()
        def integral(z):
            return np.sum(z*dx)/(n*40)
        def pin(x):
            e=y-x
            return np.maximum(k*e,(k-40)*e).mean()/40
        self.check([integral(left),integral(right)],[pin(q),pin(p)])
        good=integral(np.maximum(left-right,0))
        bad=integral(np.maximum(right-left,0))
        summary=np.array([pin(q),pin(p),good,bad])
        self.area(r["area"],summary)
        w=r["counterexample"]
        if (right>left).any():
            idx=int(np.argmax(right-left))
            assert w is not None and t[idx]==w["start_inclusive"] and w["end_exclusive"]>t[idx]
            here=(t>=t[idx])&(t<w["end_exclusive"])
            assert np.all(left[here]==w["reference_units"]) and np.all(right[here]==w["candidate_units"])
            # Explicitly replay both decisions at the first adverse threshold.
            u=t[idx]
            def consequence(x):
                return (40-k)*np.count_nonzero((y<=u)&(u<x))+k*np.count_nonzero((x<=u)&(u<y))
            assert consequence(q)==w["reference_units"] and consequence(p)==w["candidate_units"]
        else:
            assert w is None and bad==0
        return summary

    def summary(self,x,r):
        old,new,pos,neg=x
        self.area(r["area"],x)
        self.check(r["worst"],pos-K*neg)
        self.check(old-new,pos-neg)
        if abs(pos-neg)<EPS:
            assert r["critical"]=="Unresolved"
        elif pos<neg:
            assert r["critical"]=="NoInitialAdvantage"
        elif neg==0:
            assert r["critical"]=="Never"
        elif neg<EPS:
            assert r["critical"]=="Unresolved"
        else:
            self.check(r["critical"]["Ratio"]*neg,pos)
        return dict(gain=float(pos-neg),reference=float(old),candidate=float(new),
                    worst=r["worst"],critical=r["critical"])

    def assess(self,y,q,p,r):
        cities=len(y)
        actual=int(np.isfinite(y).sum())
        assert r["scheduled"]==cities*NZ and r["observed"]==actual
        assert len(r["cells"])==cities*15
        results=np.zeros((cities,3,5,4))
        adverse=np.zeros((cities,3,5),dtype=bool)
        means=[]
        for c in range(cities):
            ok=np.isfinite(y[c])
            assert ok.any()
            target=y[c,ok]
            # Direct independent WIS from two interval widths and miss penalties.
            def scores(pred):
                l95,l80,m,h80,h95=pred[c,ok].transpose(2,0,1)
                truth=target[:,None]
                def score(lo,hi,a):
                    return (hi-lo+np.maximum(0,lo-truth)/a+np.maximum(0,truth-hi)/a).mean()
                mae=np.mean(abs(m-truth))
                return [mae,(mae/2+score(l80,h80,.1)/10+score(l95,h95,.025)/40)/2.5]
            means.append([scores(q),scores(p)])
            for d in range(3):
                for j,k in enumerate(A):
                    cell=r["cells"][c*15+d*5+j]
                    assert (cell["station"],cell["lead"],cell["numerator"],cell["n"])==(c,d+1,k,len(target))
                    results[c,d,j]=self.diagram(target,q[c,ok,d,j],p[c,ok,d,j],k,cell)
                    adverse[c,d,j]=cell["counterexample"] is not None
        med=2*results[:,:,2,:].mean(axis=(0,1))
        wis=2*results.mean(axis=(0,1,2))
        self.check(np.array(means).mean(axis=0).T,[med[:2],wis[:2]])
        return dict(stations=cities,station_hours=actual,cells=int(adverse.size),adverse=int(adverse.sum()),
                    adverse_by_level=adverse.sum(axis=(0,1)).tolist(),dominates=bool(not adverse.any()),
                    mae=self.summary(med,r["median"]),wis=self.summary(wis,r["wis"]))


def run(mode,action):
    panel=Panel(mode)
    assert action in ("prepare","check")
    y,q,p,sources=build(panel,action=="prepare")
    if action=="prepare":
        report=json.dumps(sources,sort_keys=True,indent=2)+"\n"
        save(panel.path/"decision-sources.json",report.encode())
        print("scheduled station-hours",y.size,"observed",int(np.isfinite(y).sum()))
        return
    assert sources==json.loads((panel.path/"decision-sources.json").read_text())
    result=panel.path/"decision-profile.json"
    scores=json.loads(result.read_text())
    assert scores["candidate"]==sources["decision-candidate.bin"]
    assert scores["reference"]==sources["decision-targets.bin"]
    audit=Audit()
    accounts={"all":audit.assess(y,q,p,scores["all"])}
    if not panel.simulated:
        accounts["br"]=audit.assess(y[:4],q[:4],p[:4],scores["br"])
    else:
        assert scores["br"] is None
    report=dict(trial=mode,profile_sha256=filehash(result),source_sha256=sources,
                largest=audit.biggest,compared=audit.comparisons,segments=audit.boundaries,regions=accounts)
    save(panel.path/"decision-audit.json",(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())
    print("regions",accounts,"max",audit.biggest,"checks",audit.comparisons,"segments",audit.boundaries)


if __name__=="__main__":
    run(*sys.argv[1:])
