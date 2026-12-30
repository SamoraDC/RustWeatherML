"""L4. Restore open hourly covariates. Never import training or validation loaders.
Uses the old study code ONLY for exact translation of its input representation.
"""
from pathlib import Path
import os, sys, json, time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import OLD, OUT, DATA, sha, dump

BASE=DATA.parent
RAW=BASE/"explora_pool"
TABLE=BASE/"linhas_pool/cru_temp_plain_p3"
OUT=OUT/"regions"
OUT.mkdir(exist_ok=True,parents=True)
os.environ["NUMBA_CACHE_DIR"]=str(OUT/"numba")
os.environ["NUMBA_NUM_THREADS"]="1"
sys.path[:0]=[str(OLD/"s11"),str(OLD/"s8"),str(OLD)]
import crua
import history
import motor2
import arnes
assert Path(arnes.R).resolve()==BASE.resolve()

T=17544
START=366*24
UNTIL=START-7*24
COMP=OLD/"s11/pool_cru_temp_plain_s1.npz"


def r(name):
    f=TABLE/(name+".npy")
    assert f.resolve().is_relative_to((BASE/"linhas_pool").resolve())
    return np.load(f,mmap_mode="r",allow_pickle=False)


def geometry():
    j=json.loads((RAW/"pool.json").read_text())
    assert len(j["nomes"])==618
    lat,lon,elev=(np.array(j[k],float) for k in ("lat","lon","elev"))
    u=np.flatnonzero(j["usa"])
    assert len(u)==541
    cells=np.floor((lat+90)/8).astype(int)*100+np.floor((lon+180)/8).astype(int)
    unique,index=np.unique(cells,return_inverse=True)
    fold=(np.random.default_rng(20261225).permutation(len(unique))%5)[index]
    with np.load(COMP,allow_pickle=False) as z:
        assert np.array_equal(z["U"],u) and np.array_equal(z["cel"],cells[u])
    xyz=np.stack([np.cos(np.radians(lat[u]))*np.cos(np.radians(lon[u])),
                  np.cos(np.radians(lat[u]))*np.sin(np.radians(lon[u])),
                  np.sin(np.radians(lat[u]))],1)
    km=6371*np.arccos(np.clip(xyz@xyz.T,-1.,1.))
    splits=[]
    for k in range(5):
        test=fold[u]==k
        train=(~test)&(km[:,test].min(1)>=150)
        separation=km[train][:,test].min()
        assert separation>=150 and not set(cells[u][test]).intersection(cells[u][train])
        print("fold",k,train.sum(),test.sum(),round(separation,1),flush=True)
        splits.append(dict(train=np.flatnonzero(train).tolist(),test=np.flatnonzero(test).tolist(),km=separation))
    return u,lat,lon,elev,cells[u],splits


def inputs(ix,lat,lon,elev,mutate=None):
    z,o=motor2.camada("explora_pool",ix)
    assert o.shape==(len(ix),T,10)
    if mutate is not None:
        o[:,mutate:,0]+=100.
    p=np.asarray(np.load(RAW/"Z_P.npy",mmap_mode="r",allow_pickle=False)[ix])
    x,names,base,_,truth=crua.atributos_crus("temp",z,lat[ix],lon[ix],o,24)
    extra=history.plain(z,p,o[...,2].astype(float),lat[ix],lon[ix],elev[ix],24)
    return np.concatenate((truth[...,None],base[...,None],x,extra),-1).astype("<f4"),names+history.PLAIN


def prep():
    u,lat,lon,elev,cells,splits=geometry()
    names=json.loads((TABLE/"nomes.json").read_text())
    assert len(names)==59 and len(set(names))==59
    h,s,y=r("h"),r("s"),r("y")
    assert h.min()>=14*24 and h.max()<T and np.isfinite(y).all() and np.array_equal(np.unique(s),u)
    assert (s[1:]>=s[:-1]).all()
    z=r("X")
    assert z.shape==(len(s),59)
    # Exactly the ordering of the preexisting year-one sample. No use of the second year.
    train=h<UNTIL
    am=np.asarray(z[np.flatnonzero(train)[::9]])[:,list(range(59))]
    with np.errstate(invalid="ignore"):
        me,sd=np.nanmean(am,0),np.nanstd(am,0)+1e-6
    scale=float(y[train].std())
    disabled=~np.isfinite(me+sd)
    assert [names[i] for i in np.flatnonzero(disabled)]==["d_ecmwf_aifs025_single"]
    me[disabled]=sd[disabled]=0
    with np.load(COMP,allow_pickle=False) as refs:
        assert scale==float(refs["ey"])
        assert refs["P"].shape==(541,365,8,2)
        refs["P"].astype("<f4").tofile(OUT/"reference.f32")
    del z,am
    meta=dict(stations=u.tolist(),cells=cells.tolist(),splits=splits,inputs=names,
              scales=dict(mean=me.tolist(),scale=sd.tolist(),unit=scale),
              time_steps=T,cut=UNTIL,reference=sha(COMP),rows=len(s))
    print("unit",scale,"rows",len(s),"year one",train.sum(),flush=True)
    # Regression test for a planted error in reports not yet admissible.
    sample,n=inputs(u[:2],lat,lon,elev)
    assert n==names
    altered,_=inputs(u[:2],lat,lon,elev,mutate=START)
    assert np.array_equal(sample[:,:START+24,1:],altered[:,:START+24,1:],equal_nan=True)
    assert not np.array_equal(sample[:,START+24:,2:],altered[:,START+24:,2:],equal_nan=True)
    del sample,altered
    print("poisoned observations correctly isolated",flush=True)
    part=OUT/"hours.part"
    if part.exists():
        assert part.stat().st_size%(T*61*4)==0
        start=part.stat().st_size//(T*61*4)
        assert json.loads((OUT/"hours.meta").read_text())==meta
    else:
        start=0
        (OUT/"hours.meta").write_text(json.dumps(meta,allow_nan=False))
    t0=time.monotonic()
    with part.open("ab") as f:
        for begin in range(start,len(u),6):
            ix=u[begin:begin+6]
            rows,n=inputs(ix,lat,lon,elev)
            assert n==names and rows.shape==(len(ix),T,61)
            z=r("X")
            for j,c in enumerate(ix):
                ixrow=np.s_[np.searchsorted(s,c):np.searchsorted(s,c+1)]
                at=h[ixrow]
                t=np.arange(T)
                ok=np.isfinite(rows[j,:,0]-rows[j,:,1])&(t>=14*24)&(t%3==(begin+j)%20%3)
                assert np.array_equal(at,np.flatnonzero(ok)),(c,len(at),ok.sum())
                assert np.array_equal(y[ixrow],rows[j,at,0]-rows[j,at,1])
                # Exact check on all original non-decimated features, including the location of all NaNs.
                if not np.array_equal(z[ixrow],rows[j,at,2:],equal_nan=True):
                    diff=np.abs(z[ixrow]-rows[j,at,2:])
                    err=np.nanmax(diff,axis=0)
                    raise ValueError((c,[(name,float(a)) for name,a in zip(names,err) if a>0]))
            del z
            rows.tofile(f)
            f.flush()
            if begin%30==0 or begin+len(ix)==len(u):
                print("verified",begin+len(ix),"elapsed",round(time.monotonic()-t0),flush=True)
    assert part.stat().st_size==541*T*61*4
    meta["sha256"]=sha(part)
    part.replace(OUT/"hours.f32")
    (OUT/"hours.json").write_text(json.dumps(meta,allow_nan=False))
    print("all hourly features eligible, sha256",meta["sha256"],flush=True)


if __name__=="__main__":
    prep()
