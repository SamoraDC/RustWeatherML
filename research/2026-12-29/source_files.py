"""Unpack only the named historical years, and check a Rust panel against independent readers.
No model fitting. The reference never imports a station-processing module from the old project.
"""
import csv
import datetime as dt
from collections import Counter
import gzip
import io
import json
from pathlib import Path
import sys
import zipfile
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import CACHE, DATA, OUT, META, CITIES, array, sha
from transfer_prep import BASE, START, END, H, CLOCK, RANGES, distance, cell, cities

PLACE = OUT/"sources"
HISTORY = OUT/"transfer/metadata.json"
INSTRUMENTS = ("isd_lite","ghcnh","metar","synop","dwd_poi","metno_blindern","metno")
PHYS = ["dew_point_2m","cloud_cover","wind_speed_10m","wind_direction_10m","wind_gusts_10m","pressure_msl","shortwave_radiation"]
UNITS = ["°C","%","m/s","°","m/s","hPa","W/m²"]
MEASURES = ("I_dew","I_cloud","I_ws","I_wd","I_gust","I_pres","I_rad")
WIDTH=43
NAMES = ["SBSP","SBRJ","SBSJ","SBKP","NYC","LAX","EGLC","EDDB","01492","RJTT","ZSSS","ZUCK","ZSNJ","OMDB"]

def immutable(file,payload):
    if file.exists():
        assert file.read_bytes()==payload, file
    else:
        with file.open('xb') as stream:
            stream.write(payload)

def dump(file,doc):
    immutable(file,(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())

def files(ident,portion):
    assert ident.isalnum() and portion in ("pool_f","pool_t")
    for s,t in RANGES:
        yield BASE/"previas"/portion/f"{ident}_{s}_{t}.json", (s-START).days*24, ((t-START).days+1)*24

def selected():
    rows=json.loads(HISTORY.read_text())["stations"]
    grid=[]
    no=[]
    for q in rows:
        if q["source"]=="city":
            continue
        assert q["eligible"]
        i=q["name"]
        if not all(path.is_file() and not path.is_symlink() for portion in ("pool_f","pool_t") for path,_,_ in files(i,portion)):
            no.append(i)
            continue
        grid.append(q)
    assert set(no)=={"A031","DIAP","CYEV"}
    assert len(grid)==len(set(q["name"] for q in grid))==73
    assert len({g['cell'] for g in grid})==47
    return grid

def package():
    grid=selected()
    PLACE.mkdir(exist_ok=True)
    folder=PLACE/"inmet"
    folder.mkdir(exist_ok=True)
    measured=Counter()
    digests={}
    def note(p):
        assert p.is_file() and not p.is_symlink()
        digests[str(p.relative_to(CACHE))]=sha(p)
    note(HISTORY)
    icao=json.loads((BASE/"pool/icao_meteostat.json").read_text())
    note(BASE/"pool/icao_meteostat.json")
    named={}
    for year in (2024,2025):
        source=CACHE/"inmet"/f"{year}.zip"
        note(source)
        with zipfile.ZipFile(source) as z:
            for q in grid:
                s=q["name"]
                if q["source"]=="inmet":
                    name,=[n for n in z.namelist() if n.lower().endswith(".csv") and f"_{s}_" in n]
                    text=z.read(name).decode("latin1")
                    assert "BULBO SECO" in text.splitlines()[8].split(';')[7]
                    immutable(folder/f"{s}_{year}.csv",text.encode())
                    note(folder/f"{s}_{year}.csv")
                else:
                    assert q["source"]=="meteostat" and s in icao
                    assert named.setdefault(icao[s],s)==s
                    p=BASE/'meteostat_pool'/f'{s}_{year}.csv.gz'
                    note(p)
                    with gzip.open(p,"rt") as f:
                        reader=csv.reader(f)
                        field=next(reader)
                        if "temp_source" not in field:
                            assert "temp" not in field
                            continue
                        src=field.index("temp_source")
                        measured.update(row[src] for row in reader if row)
        for s in NAMES:
            path=(CACHE/'meteostat'/f'01492_{year}_full.csv.gz') if s=="01492" else (BASE/'metar'/f'{s}_{year}.csv.gz')
            note(path)
    for q in grid:
        for portion in ("pool_t","pool_f"):
            for p,_,_ in files(q['name'],portion):note(p)
    note(DATA/"obs.npy")
    assert len(named)==36
    assert len(set(icao.values()) & set(named))==36
    manifest=dict(start=str(START),exclusive=str(END),site_count=len(grid),sites=grid,files=digests,
            providers=dict(measured),mapping=named,labels=INSTRUMENTS,phys=PHYS,models=META['modelos'][:7])
    dump(PLACE/"manifest.json",manifest)
    print("stations",len(grid),"sources",len(digests),"temperature flags",measured,flush=True)

def reference_labels(s,kind):
    groups=[set() for _ in range(H)]
    for year in (2024,2025):
        if kind=="inmet":
            with zipfile.ZipFile(CACHE/"inmet"/f"{year}.zip") as archive:
                filename,=[v for v in archive.namelist() if f"_{s}_" in v and v.lower().endswith(".csv")]
                lines=archive.read(filename).decode('latin1').splitlines()
            for row in csv.reader(lines[9:],delimiter=';'):
                if not row:continue
                date=dt.date.fromisoformat(row[0].replace("/","-"))
                hour=int(row[1].strip()[:2])
                assert date.year==year and 0<=hour<24
                k=(date-START).days*24+hour
                if 0<=k<H and row[7].strip():
                    x=np.float32(row[7].replace(",","."))
                    if x>-9990:groups[k].add(float(x))
        else:
            with gzip.open(BASE/"meteostat_pool"/f"{s}_{year}.csv.gz","rt") as f:
                for row in csv.DictReader(f):
                    if not row:continue
                    date=dt.date(int(row['year']),int(row['month']),int(row['day']))
                    hour=int(row["hour"])
                    assert date.year==year and 0<=hour<24
                    k=(date-START).days*24+hour
                    if 0<=k<H and row.get("temp_source") in INSTRUMENTS and row["temp"]:
                        x=np.float32(row["temp"])
                        if np.isfinite(x):groups[k].add(float(x))
    raw=np.array([next(iter(t)) if len(t)==1 else np.nan for t in groups],dtype="<f4")
    # A trailing window can reproduce a repetition detector, without looking ahead.
    ok=(raw>=-60)&(raw<=56)
    bad=np.zeros(H,dtype=bool)
    z=np.lib.stride_tricks.sliding_window_view(raw,18)
    bad[17:]=(z==z[:,-1:]).all(axis=1)
    ready=np.where(ok & ~bad,raw,np.nan)
    jumps=0
    for k in np.flatnonzero(np.abs(np.diff(ready))>15)+1:
        if abs(ready[k]-ready[k-1])>15:
            ready[k]=np.nan
            jumps+=1
    return ready,dict(measured=int(np.isfinite(raw).sum()),conflicts=sum(len(t)>1 for t in groups),
                      bounds=int((np.isfinite(raw)&~ok).sum()),repeated=int((bad&ok).sum()),jump=jumps,
                      admitted=int(np.isfinite(ready).sum()))

def panel(p,i):
    return np.memmap(p,mode="r",dtype="<f4",shape=(73,H,WIDTH))[i]

def check():
    manifest=json.loads((PLACE/"manifest.json").read_text())
    for p,want in manifest["files"].items():
        assert sha(CACHE/p)==want,p
    path=PLACE/"pool.f32"
    assert path.stat().st_size==73*H*WIDTH*4
    allqc={}
    counts=np.zeros((3,14),int)
    low=np.full((3,14),np.inf)
    high=-low
    gaps=[]
    for i,q in enumerate(selected()):
        assert q==manifest['sites'][i]
        s=q["name"]
        data=panel(path,i)
        actual=data[:,0]
        expected,diag=reference_labels(s,q["source"])
        np.testing.assert_array_equal(expected,actual,err_msg=s)
        a=data[:,1:].reshape(H,3,14)
        assert not np.isinf(a).any()
        dist=[]
        for group in ("pool_t","pool_f"):
            for f,l,u in files(s,group):
                w=json.loads(f.read_text())
                assert w['utc_offset_seconds']==0 and w['hourly']['time']==CLOCK[l:u].tolist()
                dist.append(distance(q["lat"],q["lon"],w['latitude'],w['longitude']))
                for lead in range(1,4):
                    if group=="pool_t":
                        keys=[f"temperature_2m_previous_day{lead}_{m}" for m in META['modelos'][:7]]
                        k0=0
                        units=["°C"]*7
                    else:
                        keys=[f"{var}_previous_day{lead}" for var in PHYS]
                        k0=7
                        units=UNITS
                    for k,key in enumerate(keys,k0):
                        assert w['hourly_units'][key]==units[k-k0]
                        v=np.asarray(w['hourly'][key],dtype="<f4")
                        np.testing.assert_array_equal(v,a[l:u,lead-1,k],err_msg=f"{s}/{key}")
        assert max(dist)<100.
        counts+=np.isfinite(a).sum(0)
        low=np.minimum(low,np.min(np.where(np.isfinite(a),a,np.inf),axis=0))
        high=np.maximum(high,np.max(np.where(np.isfinite(a),a,-np.inf),axis=0))
        diag.update(physical=int(np.isfinite(a[:,:,7:]).all(2).sum()),max_km=max(dist))
        old=np.load(BASE/'explora_pool/obs.npy',mmap_mode="r",allow_pickle=False)[q['index'],182*24:182*24+H,0]
        diag.update(only_causal=int((np.isfinite(actual)&np.isnan(old)).sum()),only_legacy=int((np.isfinite(old)&np.isnan(actual)).sum()),
                    changed_value=int((np.abs(old-actual)>1e-5).sum()))
        allqc[s]=diag
        if not diag["admitted"]:gaps.append(s)
    total={k:sum(v[k] for v in allqc.values()) for k in allqc[gaps[0] if gaps else list(allqc)[0]] if k!="max_km"}
    total['max_km']=max(v['max_km'] for v in allqc.values())
    city=np.fromfile(PLACE/"city.f32","<f4").reshape(14,-1)
    assert city.shape==(14,(dt.date(2026,1,1)-dt.date(2024,2,1)).days*24)
    ref=array("obs",True)[:,:city.shape[1],0]
    city_check={}
    for i,c in enumerate(CITIES):
        a=city[i];b=ref[i]
        ok=np.isfinite(a)&np.isfinite(b)
        city_check[c]=dict(shared=int(ok.sum()),same=int((a[ok]==b[ok]).sum()),
                           only_original=int((np.isfinite(a)&np.isnan(b)).sum()),only_export=int((np.isnan(a)&np.isfinite(b)).sum()),
                           max_abs=float(np.abs(a[ok]-b[ok]).max()) if ok.any() else None)
    payload=dict(provenance=sha(PLACE/"manifest.json"),sha=sha(path),grid_count=int(73*H),counts=counts.tolist(),
                 min=low.tolist(),max=high.tolist(),empty=gaps,sites=allqc,totals=total,cities=city_check)
    dump(PLACE/"quality.json",payload)
    print("matched",73*H*WIDTH,"fields, empty",gaps,"QC",total,flush=True)
    print("city differences",{c:v for c,v in city_check.items() if v['shared']!=v['same'] or v['only_original'] or v['only_export']},flush=True)

if __name__=="__main__":
    assert len(sys.argv)==2
    {"package":package,"check":check}[sys.argv[1]]()
