"""Extract only the open INMET teaching files. Phase 1 uses 2024 headers only.
In phase 2 archive transport and character decoding occur here, interpretation in Rust.
"""
import csv,io,json,math,re,sys,zipfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import CACHE,OUT,sha,CITIES
from separation_review import XY
D=OUT/"h49"
D.mkdir(exist_ok=True)
HOURS=365*24
BASE=np.datetime64("2025-01-01T00")
TARGETS=XY[:,:4].T

def immutable(p,b):
    if p.exists():
        assert not p.is_symlink() and p.read_bytes()==b, p
    else:
        with p.open("xb") as f: f.write(b)

def record(x,p):
    immutable(D/p,(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)+"\n").encode())

def km(a,b,c,d):
    lat1,lat2,dlon=map(math.radians,(a,c,b-d))
    return 6371*math.acos(min(1.,max(-1.,math.sin(lat1)*math.sin(lat2)+math.cos(lat1)*math.cos(lat2)*math.cos(dlon))))

def headers(z,selected=None):
    for info in sorted(z.infolist(),key=lambda x:x.filename):
        name=info.filename
        if not name.lower().endswith(".csv"):continue
        if selected is not None and not any("_"+site+"_" in name for site in selected):
            continue
        with z.open(info) as f:
            a=[f.readline().decode("latin1").strip().split(";") for _ in range(9)]
        assert "CODIGO" in a[3][0] and "LATITUDE" in a[4][0] and "LONGITUDE" in a[5][0],name
        code=a[3][1].strip()
        assert re.fullmatch("[A-Z][A-Z0-9]{3}",code) and "_"+code+"_" in name,(name,code)
        lat,lon=[float(q[1].strip().replace(",",".")) for q in a[4:6]]
        assert -90<=lat<=90 and -180<=lon<=180
        assert a[8][0].strip()=="Data" and "UTC" in a[8][1] and "BULBO SECO" in a[8][7],name
        yield code,lat,lon,info

def inventory():
    path=CACHE/"inmet/2024.zip"
    assert not path.is_symlink()
    all_sites={}
    bad=set()
    with zipfile.ZipFile(path) as z:
        for key,a,b,i in headers(z):
            row=(a,b)
            if km(*all_sites.setdefault(key,row),*row)>1:bad.add(key)
    selected=[]
    for code,(a,b) in sorted(all_sites.items()):
        if code in bad:continue
        use=[i for i,(u,v) in enumerate(TARGETS) if 15<=km(a,b,u,v)<=200]
        if use:selected.append(dict(id=code,lat=a,lon=b,targets=use))
    counts=[sum(i in row["targets"] for row in selected) for i in range(4)]
    assert min(counts)>=2
    record(dict(origin=sha(path),stations=len(all_sites),moved=sorted(bad),cities=CITIES[:4],
                counts=counts,sites=selected),"inventory.json")
    print(len(all_sites),"sites total,",len(selected),"selected,",counts,"per city",sorted(bad),"moved")

def extract():
    source=D/"inventory.json"
    j=json.loads(source.read_text())
    assert j["origin"]==sha(CACHE/"inmet/2024.zip")
    selected={q["id"]:q for q in j["sites"]}
    path=CACHE/"inmet/2025.zip"
    dest=D/"stations"
    dest.mkdir(exist_ok=True)
    assert not path.is_symlink() and not dest.is_symlink()
    used={k:[] for k in selected}
    moved=[]
    with zipfile.ZipFile(path) as z:
        for k,a,b,info in headers(z,selected):
            q=selected[k]
            if km(a,b,q["lat"],q["lon"])>1:
                moved.append(dict(id=k,name=info.filename))
                continue
            text=z.read(info).decode("latin1")
            name=k+"-"+str(len(used[k]))+".csv"
            immutable(dest/name,text.encode())
            used[k].append(dict(file=name,sha256=sha(dest/name),lat=a,lon=b,entry=info.filename))
    record(dict(origin=sha(path),inventory=sha(source),sources=used,moved=moved),"sources.json")
    print("2025",sum(map(len,used.values())),"files, no files for",[k for k,v in used.items() if not v],"moved",moved)

def check():
    import datetime as dt
    j=json.loads((D/"sources.json").read_text())
    assert j["inventory"]==sha(D/"inventory.json")
    x=np.fromfile(D/"peers.f32",dtype="<f4").reshape(len(j["sources"]),HOURS)
    seen=[]
    for number,(key,files) in enumerate(j["sources"].items()):
        vals={}
        for file in files:
            name=D/"stations"/file["file"]
            assert sha(name)==file["sha256"]
            table=csv.reader(io.StringIO(name.read_text()),delimiter=";")
            for _ in range(9): next(table)
            for row in table:
                if not row:continue
                day,hh=row[:2]
                moment=dt.datetime.strptime(day.replace("/","-")+" "+hh,"%Y-%m-%d %H00 UTC")
                assert moment.year==2025
                i=(moment.timetuple().tm_yday-1)*24+moment.hour
                v=row[7].strip()
                if v and v!="-9999": vals.setdefault(i,set()).add(np.float32(v.replace(",",".")))
        expected=np.full(HOURS,np.nan,"f")
        last=None
        count=0
        for i in range(HOURS):
            a=vals.get(i,set())
            v=next(iter(a)) if len(a)==1 else None
            count=(count+1 if last==v else 1) if v is not None else 0
            last=v
            if v is not None and -60<=v<=56 and count<18 and not (i and abs(expected[i-1]-v)>15):expected[i]=v
        np.testing.assert_array_equal(x[number],expected,err_msg=key)
        seen.append(int(np.isfinite(expected).sum()))
    record(dict(panel=sha(D/"peers.f32"),stations=len(seen),hours=HOURS,
                finite=sum(seen),counts=dict(zip(j["sources"],seen))),"peers.json")
    print("peers",len(seen),"hours",HOURS,"readings",sum(seen))

if __name__=="__main__":
    {"inventory":inventory,"extract":extract,"check":check}[sys.argv[1]]()
