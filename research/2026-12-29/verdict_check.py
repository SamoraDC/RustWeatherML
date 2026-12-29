"""Adversarial cross-check of the locked H51 decision. See verdict.md.
One program for artificial checks, a second explicit mode for a *saved* decision.
Uses no package or source from the model, evaluation or previous audit programs.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.special import erf, ndtri
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[2]
R35 = ROOT/"data/cache/r35"
R48 = ROOT/"data/cache/r48"
OUT = R35/"verdict-51"
EXE = OUT/"audit"
DRAWS = OUT/"weeks.bin"
DEST = R48/"h51"
N, H, K, L = 14, 3024, 18, 3
CITIES = ("sao_paulo rio_de_janeiro sao_jose_dos_campos campinas new_york los_angeles "
          "london berlin oslo tokyo shanghai chongqing nanjing dubai").split()
START = np.datetime64("2025-09-28T00","h")
DATES = START + np.arange(H).astype("timedelta64[h]")
SHAPE = (N,H,L)
LEGACY = "v3 J3 J1 trees own published"
REF = "models trees own own_spread published published_spread"
SAVED = "lagged v3 J1 pilot full static magnitude old residual"
assert DATES[-1]==np.datetime64("2026-01-31T23","h") and 168*K==H

def digest(path):
    assert path.is_file() and not path.is_symlink()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def pin(path,manifest):
    items={line[66:]:line[:64] for line in (R35/(manifest+"-freeze.sha256")).read_text().splitlines()}
    assert items[str(path.relative_to(ROOT))]==digest(path),path

def save(path,content):
    data=content if isinstance(content,bytes) else content.encode()
    if path.exists():
        assert not path.is_symlink() and path.read_bytes()==data,path
    else:
        with path.open("xb") as f: f.write(data)

def same(a,b):
    np.testing.assert_array_equal(a,b)

def keys(a,b,c):
    same(a, np.broadcast_to(np.array(CITIES,dtype="S64")[:,None,None],SHAPE))
    same(b, np.broadcast_to(np.datetime_as_string(DATES,unit="h").astype("S24")[None,:,None],SHAPE))
    same(c, np.broadcast_to(np.arange(1,4),SHAPE))

def read_table(path,names,kind):
    assert path.is_file() and not path.is_symlink()
    cols=["city","hour","lead","truth"]+names.split()
    with path.open("r") as stream:
        assert stream.readline().strip().split(",")==cols
        types=["S64","S24","i8"]+[kind]*(len(cols)-3)
        a=np.loadtxt(stream,delimiter=",",dtype=list(zip(cols,types))).reshape(SHAPE)
    keys(a["city"],a["hour"],a["lead"])
    assert not np.isinf(a["truth"]).any()
    for field in cols[4:]: assert np.isfinite(a[field]).all()
    same(a["truth"],np.repeat(a["truth"][...,:1],3,axis=-1))
    return a

def raw(path,shape):
    assert not path.is_symlink() and path.stat().st_size==np.prod(shape)*8
    return np.memmap(path,dtype="<f8",mode="r",shape=shape)

def risks():
    # Require the earlier decision and numerical verification before
    # touching files with temperatures. Historical points are read from
    # the stored H35 panel, entirely outside the new model.
    pin(DEST/"verdict.json","h51-verdict")
    pin(DEST/"point.csv","h51-verdict")
    for field in ("forecast0.bin","forecast1.bin","input-8760-0.bin","input-8760-1.bin"):
        pin(DEST/field,"h51-forecast")
    for field in ("thermometer-8760.bin","scores0.bin","scores1.bin"):
        pin(DEST/field,"h51-verify")
    pin(R35/"paired-trial.csv","review35")
    for name in ("lagged.csv","lag2.csv"):
        pin(R48/name,"replay-r48")
    old=read_table(R35/"paired-trial.csv",LEGACY,"f4")
    point=read_table(DEST/"point.csv",SAVED,"f8")
    target=raw(DEST/"thermometer-8760.bin",(N,8760,3))[:,-H:]
    same(target[...,0],np.broadcast_to(np.arange(N)[:,None],(N,H)))
    same(target[...,1],np.broadcast_to(DATES.astype(int),(N,H)))
    y=np.repeat(target[...,2,None],L,axis=-1)
    same(old["truth"],y)
    same(point["truth"],y)
    for q in ("v3","J1"): same(old[q],point[q])
    a=np.empty((*SHAPE,43),dtype="<f8")
    a[...,0],a[...,1],a[...,2]=y,old["v3"],old["J1"]
    for lag,filename in enumerate(["lagged","lag2"]):
        base=read_table(R48/(filename+".csv"),REF,"f4")
        same(base["truth"],y)
        weather=raw(DEST/f"input-8760-{lag}.bin",(N,8760,L,49))[:,-H:]
        same(weather[...,0],np.broadcast_to(np.arange(N)[:,None,None],SHAPE))
        same(weather[...,1],np.broadcast_to(DATES.astype(int)[None,:,None],SHAPE))
        same(weather[...,2],np.broadcast_to(np.arange(1,4),SHAPE))
        same(weather[...,3],np.broadcast_to(np.where(np.arange(N)==8,24,1+lag)[:,None,None],SHAPE))
        law=raw(DEST/f"forecast{lag}.bin",(*SHAPE,6,27))
        scores=raw(DEST/f"scores{lag}.bin",(*SHAPE,6,2))
        same(np.isfinite(scores),np.broadcast_to(np.isfinite(y)[...,None,None],scores.shape))
        assert np.isfinite(law).all()
        q=a[...,3+20*lag:23+20*lag]
        q[...,0],q[...,1]=base["published"],base["published_spread"]
        q[...,2:4]=weather[...,21:23]
        q[...,4:16:2]=law[...,0]
        q[...,5:16:2]=scores[...,1]
        q[...,16:20]=law[...,1,[3,4,2,5]]
        if lag==0:
            for j,name in zip((0,2,6,8,10,12,14),"lagged pilot full static magnitude old residual".split()):
                same(q[...,j],point[name])
        else:
            same(q[8],a[8,...,3:23])
    return a

def artificial():
    # Vary the effective population per station and week, keep a single
    # observed value per station-hour. No real weather files are loaded.
    rng=np.random.default_rng(787021)
    a=np.empty((*SHAPE,43),dtype="<f8")
    y=rng.normal(10,4,size=(N,H,1))
    hidden=rng.random(y.shape)<np.linspace(0,.19,N)[:,None,None]
    a[...,0]=np.where(hidden,np.nan,y)
    a[...,1]=y+rng.normal(size=SHAPE)
    a[...,2]=y+rng.normal(size=SHAPE)*1.03
    for j in range(2):
        q=a[...,3+j*20:23+j*20]
        q[...,0]=y+rng.normal(size=SHAPE)
        q[...,1]=rng.uniform(.1,2,size=SHAPE)
        q[...,2]=y+rng.normal(size=SHAPE)
        q[...,3]=rng.uniform(.1,2,size=SHAPE)
        q[...,4:16:2]=y[...,None]+rng.normal(size=(*SHAPE,6))
        q[...,4]=q[...,2]
        q[...,5:16:2]=np.where(hidden[...,None],np.nan,rng.gamma(1,.62,size=(*SHAPE,6)))
        # Deterministic shifts over blocks make wrong bootstrap groupings visible.
        q[...,6]+=np.repeat(np.linspace(-1,.5,K),168)[None,:,None]
        q[...,7]*=np.repeat(np.linspace(.8,1.4,K),168)[None,:,None]
        q[...,16:20]=q[...,6,None]+np.array([-1.25,1.14,-2.12,2.02])
    return a

def call(a):
    out=subprocess.run([EXE,DRAWS],input=a.tobytes(),capture_output=True,check=True)
    d={}
    for row in out.stdout.decode("ascii").splitlines():
        k,value=row.split("\t")
        assert k not in d
        d[k]=float(value)
    assert all(np.isfinite(list(d.values())))
    return d

def normal(delta,scale):
    z=delta/scale
    return delta*erf(z/np.sqrt(2))+scale*(np.sqrt(2)*np.exp(-z*z*.5)-1)/np.sqrt(np.pi)

def ref(a):
    """Rebuild every city/lead cell and check CI and resampling against SciPy."""
    weights=np.fromfile(DRAWS,dtype="u1").reshape(4096,K).astype(float)
    y=a[...,0]
    r=a[...,3:23]
    e=r[...,0]-y
    n=r[...,6]-y
    checks={}
    for i in range(N):
        for l in range(3):
            row=f"cell.{i}.{l}."
            mask=np.isfinite(y[i,:,l])
            checks[row+"pairs"]=int(mask.sum())
            for m,x in [("lagged",r[...,0]),("full",r[...,6]),("v3",a[...,1]),("J1",a[...,2])]:
                err=(x[i,:,l]-y[i,:,l])[mask]
                checks[row+m+".mae"]=np.mean(abs(err))
                if m in ("v3","J1"): continue
                baseerr=m=="lagged"
                q=r[i,mask,l]
                checks[row+m+".rmse"]=np.linalg.norm(err)/np.sqrt(err.size)
                checks[row+m+".bias"]=np.mean(err)
                checks[row+m+".crps"]=(normal(err,q[:,1]) if baseerr else q[:,7]).mean()
                checks[row+m+".within_one"]=np.mean(abs(err)<=1.)
                for z,p in enumerate([80,95]):
                    w=ndtri(.5+p/200)*q[:,1]
                    lo,hi=(q[:,0]-w,q[:,0]+w) if baseerr else (q[:,16+2*z],q[:,17+2*z])
                    reading=y[i,mask,l]
                    checks[row+m+f".p{p}"]=np.mean((lo<=reading)&(reading<=hi))
    for name,x,z in [("mae",abs(e),abs(n)),("crps",normal(e,r[...,1]),r[...,7])]:
        key=f"primary.{name}.all."
        b=np.nansum(x.reshape(N,K,-1),axis=2).T
        c=np.nansum(z.reshape(N,K,-1),axis=2).T
        assert np.min(b)>0
        ratio=c.sum(0)/b.sum(0)
        saved=100*(1-ratio).mean()
        influence=np.mean((b*ratio-c)/b.mean(0),axis=1)*100
        std=influence.std(ddof=1)/np.sqrt(K)
        ci=t.interval(.95,df=K-1,loc=saved,scale=std)
        rr=(weights@c)/(weights@b)
        ci_b=np.percentile(100*(1-rr.mean(1)),[2.5,97.5])
        checks.update({key+k:v for k,v in [
            ("gain",saved),("se",std),("ci.0",ci[0]),("ci.1",ci[1]),
            ("p",t.sf(saved/std,K-1)),("bootstrap.0",ci_b[0]),("bootstrap.1",ci_b[1]),
            ("valid_draws",4096),
        ]})
    return checks

def compare(test,x):
    assert test.keys()<=x.keys()
    exact=("decision_gate.both_","decision_gate.checks.","screen_only")
    worst=0.
    for k,y in test.items():
        v=x[k]
        err=abs(v-y)
        assert err<=(0. if k.startswith(exact) or k.endswith(".pairs") else 1e-8),(k,v,y)
        worst=max(worst,err)
    return dict(checks=len(test),max_error=float(worst))

def verify(report, observed):
    checks={}
    for p in observed:
        if p.startswith("cell."):continue
        if p=="screen_only":
            checks[p]=report["decision_gate"]["verdict"]=="open_screen_only"
            continue
        value=report
        for k in p.split("."):
            value=value[int(k) if isinstance(value,list) else k]
        checks[p]=float(value)
    flags={k.removeprefix("decision_gate.checks."):bool(v) for k,v in observed.items()
           if k.startswith("decision_gate.checks.")}
    assert len(flags)==40
    failed=sorted(k for k,v in flags.items() if not v)
    gate=report["decision_gate"]
    assert sorted(gate["failed"])==failed and not gate["release"]
    assert gate["verdict"]==("reject" if failed else "open_screen_only")
    return dict(**compare(checks,observed),criteria=len(flags),failed=failed,
                verdict=gate["verdict"],release=False)

def deliver(d):
    def export(name,rows):
        s=io.StringIO()
        w=csv.writer(s,lineterminator="\n")
        w.writerows(rows)
        save(DEST/(name+".csv"),s.getvalue())
    fields=["pairs","v3.mae","J1.mae"]
    for team in ["lagged","full"]:
        fields.extend(f"{team}.{f}" for f in "mae crps rmse bias within_one p80 p95".split())
    cells=[["station","lead_days","scheduled",*fields]]
    for i,city in enumerate(CITIES):
        for j in range(L):
            v=[d[f"cell.{i}.{j}.{f}"] for f in fields]
            v[0]=int(v[0])
            cells.append([city,j+1,H,*v])
    export("station-lead",cells)
    weekly=[["week","start_utc","last_date_utc","mae_contribution_pct","crps_contribution_pct"]]
    for j in range(K):
        weekly.append([j+1,str(DATES[168*j])[:10],str(DATES[168*j+167])[:10],
                       *[d[f"primary.{k}.all.by_week.{j}"] for k in ("mae","crps")]])
    export("week-contributions",weekly)

def centers():
    z,c,p=np.loadtxt(io.BytesIO(subprocess.check_output([EXE,"reference"])),unpack=True)
    assert len(z)==2001
    err_c=float(abs(c-normal(z,1.)).max())
    err_t=float(abs(p-t.sf(z,17)).max())
    assert max(err_c,err_t)<1e-10
    return dict(checks=2*len(z),max_normal=err_c,max_t=err_t)

def reject_cases(a):
    # Force each failure before any summary. Invalid rows must not be discarded.
    row=a[0,0].copy()
    failures=0
    for kind in ["silently_missing","mismatched_reading","bad_width","crossed","negative_loss","truncated"]:
        bad=row.copy()
        if kind=="silently_missing":
            bad[:,0]=np.nan
            bad[:,8:20:2]=bad[:,28:40:2]=np.nan
            bad[0,9]=np.nan
        elif kind=="mismatched_reading":bad[1,0]=bad[0,0]+1
        elif kind=="bad_width":bad[0,4]=-1.
        elif kind=="crossed":bad[0,19]=bad[0,9]+1.
        elif kind=="negative_loss":bad[0,10]=-1.
        payload=bad.tobytes()
        data=payload[:6] if kind=="truncated" else payload
        v=subprocess.run([EXE,DRAWS],input=data,capture_output=True)
        assert v.returncode and not v.stdout
        if kind=="truncated":
            assert b"UnexpectedEof" in v.stderr
        else:
            assert b"panicked" in v.stderr
        failures+=1
    return failures

def main(mode):
    assert mode in ("synthetic","separated")
    weeks=np.random.default_rng(20261229).multinomial(18,[1/18]*18,size=4096)
    same(weeks.sum(1),np.full(4096,18))
    save(DRAWS,weeks.astype("u1").tobytes())
    if mode=="synthetic":
        a=artificial()
        checks=dict(reference=centers(),planted=reject_cases(a))
        path=OUT/"synthetic.json"
    else:
        for f in [EXE, DRAWS, Path(__file__).resolve(),Path(__file__).with_name("verdict.rs").resolve()]:
            pin(f,"verdict-engine")
        a=risks()
        checks={}
        path=DEST/"verdict-second.json"
    observed=call(a)
    checks.update(mode=mode,bootstrap_sha256=digest(DRAWS),rust_sha256=digest(EXE),
                  paired_rows=int(np.isfinite(a[...,0]).sum()),scheduled=int(a[...,0].size),
                  cell_and_student=compare(ref(a),observed))
    if mode=="separated":
        checks["decision"]=verify(json.loads((DEST/"verdict.json").read_bytes()),observed)
        deliver(observed)
    else:
        assert sum(k.startswith("decision_gate.checks.") for k in observed)==40
        assert observed["screen_only"]==0
    save(path,json.dumps(checks,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(checks)

if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=2:
        raise RuntimeError("active checks and an explicit mode are required")
    main(sys.argv[1])
