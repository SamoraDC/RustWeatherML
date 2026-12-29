"""Build a physically limited D2 archive without running any legacy module.
The only values exported here are temperatures, one observed and seven model outputs per UTC hour.
"""
from pathlib import Path
import ast,datetime as dt,json,math,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import DATA, OUT, META, array, sha

HOME=OUT/"transfer"
BASE=DATA.parent
START=dt.date(2024,8,1)
END=dt.date(2025,8,1)
H=(END-START).days*24
COLS=["temperature_2m_previous_day2_"+m for m in META["modelos"][:7]]
OFFSET=(START-dt.date(2024,2,1)).days*24
CLOCK=(np.datetime64(START,"h")+np.arange(H).astype("timedelta64[h]")).astype("datetime64[m]").astype(str)
D2=BASE/"previas/pool_t"
RANGES=[(START+dt.timedelta(days=i),min(END- dt.timedelta(days=1),START+dt.timedelta(days=i+55))) for i in range(0,H//24,56)]
assert len(RANGES)==7 and H==8760 and OFFSET==182*24

def cell(lat,lon):
    return math.floor((lat+90)/8)*100+math.floor((lon+180)/8)

def distance(a,b,x,y):
    r=math.radians
    q=math.sin(r(a-x)/2)**2+math.cos(r(a))*math.cos(r(x))*math.sin(r(b-y)/2)**2
    return 12742*math.asin(min(1,math.sqrt(q)))

def cities():
    node=ast.parse((BASE.parent/"codigo/locais.py").read_text())
    coords=next(ast.literal_eval(x.value) for x in node.body if isinstance(x,ast.Assign) and x.targets[0].id=="CIDADES")
    assert [s[0] for s in coords]==META["cidades"] and len(coords)==14
    return coords

def files(s):
    assert s.isalnum()
    for a,b in RANGES:
        p=D2/f"{s}_{a}_{b}.json"
        assert p.is_file() and not p.is_symlink()
        yield p,(a-START).days*24,((b-START).days+1)*24

def prepare():
    ids=sorted(p.name.split("_")[0] for p in D2.glob("*_2024-08-01_2024-09-25.json"))
    assert len(set(ids))==len(ids)==76
    coord=cities()
    known={cell(x,y) for s,x,y,_ in coord}
    meta=json.loads((BASE/"explora_pool/pool.json").read_text())
    obs=np.load(BASE/"explora_pool/obs.npy",mmap_mode="r",allow_pickle=False)
    assert obs.shape==(618,17544,10) and obs.dtype=="<f4" and len(set(meta["nomes"]))==618
    # Verify the independent metadata order in which collection was requested.
    requested={x[0]:tuple(x[1:]) for x in json.loads((BASE/"pool/ordem.json").read_text())}
    facts=[]; digests={}
    def check(s,x,y):
        d=min(distance(x,y,a,b) for _,a,b,_ in coord)
        c=cell(x,y)
        return dict(name=s,lat=x,lon=y,cell=c,nearest_km=d,new_cell=c not in known)
    table=np.full((89,H,8),np.nan,dtype="<f4")
    for j,(s,x,y,_) in enumerate(coord):
        if s=="oslo":
            continue
        i=len(facts)
        facts.append(dict(**check(s,x,y),source="city",index=j,eligible=False))
        table[i,:,0]=array("obs",True)[j,OFFSET:OFFSET+H,0]
        table[i,:,1:]=array("T",True)[j,OFFSET:OFFSET+H,1,:]
    assert len(facts)==13
    for s in ids:
        i=len(facts)
        j=meta["nomes"].index(s)
        x,y,e,kind=[meta[k][j] for k in ("lat","lon","elev","rede")]
        assert (x,y,e,kind)==requested[s] and kind in ("inmet","metar")
        q=check(s,x,y)
        table[i,:,0]=obs[j,OFFSET:OFFSET+H,0]
        errors=[]
        for f,a,b in files(s):
            data=json.loads(f.read_text())
            digests[f.name]=sha(f)
            assert data["utc_offset_seconds"]==0 and len(data["hourly"]["time"])==b-a
            assert np.array_equal(data["hourly"]["time"],CLOCK[a:b])
            errors.append(distance(x,y,data["latitude"],data["longitude"]))
            for k,col in enumerate(COLS,1):
                assert data["hourly_units"][col]=="°C" and len(data["hourly"][col])==b-a
                table[i,a:b,k]=np.asarray(data["hourly"][col],dtype="<f4")
        assert max(errors)<100, (s,errors)
        facts.append(dict(**q,source="inmet" if kind=="inmet" else "meteostat",index=j,eligible=q["nearest_km"]>=150,grid_km=max(errors)))
    assert not np.isinf(table).any() and np.nanmin(table)>=-100 and np.nanmax(table)<=80
    ok=np.isfinite(table[:,:,1:]).sum(2)>=3
    for i,f in enumerate(facts):
        f.update(observed=int(np.isfinite(table[i,:,0]).sum()),guides=int(ok[i].sum()))
    for name in [DATA/"obs.npy",DATA/"T.npy",BASE/"explora_pool/obs.npy",BASE/"explora_pool/pool.json"]:
        digests[str(name.relative_to(BASE))]=sha(name)
    HOME.mkdir(exist_ok=True)
    b=HOME/"temperature.f32"
    if b.exists():
        assert b.read_bytes()==table.tobytes()
    else:
        table.tofile(b)
    payload=dict(begin=str(START),exclusive=str(END),hours=H,stations=facts,sha=sha(b),sources=digests)
    p=HOME/"metadata.json"
    if p.exists():
        assert json.loads(p.read_text())==payload
    else:
        p.write_text(json.dumps(payload,indent=2,ensure_ascii=False)+"\n")
    print("eligible",sum(f["eligible"] for f in facts),"of",len(ids),"cells",len({f["cell"] for f in facts if f["eligible"]}),
          "new cell",sum(f["eligible"] and f["new_cell"] for f in facts))
    print("missing guidance",np.sum(~ok[:13]),np.sum(~ok[13:]),"missing reports",np.sum(np.isnan(table[:,:,0])))
    print("grid max km",max(f.get("grid_km",0) for f in facts),"sha",payload["sha"])

if __name__=="__main__":
    prepare()
