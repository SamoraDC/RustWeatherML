"""Make a local, offline illustration from the two audited artificial populations."""
from pathlib import Path
import csv
import hashlib
import io
import json
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE))
from audit_signal import LOCATION,table,cells,C
from fractions import Fraction as R

FILES={}
def read(p):
    assert p.resolve()==p and p.is_file()
    x=p.read_bytes()
    FILES[str(p.relative_to(ROOT))]=hashlib.sha256(x).hexdigest()
    return x

def build(where):
    if not __debug__:raise RuntimeError("checks required")
    # Each row stores MAE, CRPS, hit rate, worst, and mean intervention weight.
    script=read(Path(__file__).resolve())
    assert script
    read(HERE/"audit_signal.py")
    read(HERE/"audit_confidence.py")
    ca=json.loads(read(LOCATION/"confidence.json"))
    cb=json.loads(read(LOCATION/"audit.json"))
    for q in (ca,cb):
        assert q["mode"]=="designed_example" and not q["release"] and not q["previous_weather_used"]
    source=read(LOCATION/"confidence.csv")
    trial=read(LOCATION/"example.csv")
    assert hashlib.sha256(source).hexdigest()==ca["sha256"]
    assert hashlib.sha256(trial).hexdigest()==cb["input_sha256"]
    A={};B={}
    names=["unchanged","neutral","always_small","same_mean","uniform_exact","notice","opposite"]
    quality=["mae","crps","within_one","worst"]
    for row in csv.DictReader(io.StringIO(source.decode())):
        k=int(row["difference"])
        v=A.setdefault(k,[])
        assert row["policy"]==names[len(v)]
        v.append([float(row[x]) for x in quality+["mean_neutral_weight"]])
    assert sorted(A)==list(range(-30,31)) and all(len(v)==7 for v in A.values())
    names2=["unchanged","always_full","always_small","same_mean","uniform_exact","weak_signal","reversal"]
    base=[[cb["forecast_outcomes"][name][v] for v in quality+["mean_weight"]] for name in names2]
    # All contingency tables use only these margins. No weather scores are available here.
    values=cells(R(0),R(1,10))
    for h in range(941):
        v=table(values,h)
        sel=[float(x) for x in [*v[:4],v[6]]]
        B[h]=base[:5]+[sel,base[6]]
        assert B[h][5][4]==B[h][3][4]==B[h][4][4]==float(C)
        assert (sel[1]<base[0][1])==(h>=488)
        assert (sel[0]<base[0][0])==(h>=498)
        assert (sel[0]<=.995*base[0][0] and sel[1]<=.995*base[0][1])==(h>=519)
    assert B[517]==base and B[417][5]==base[6] and A[5][5][1]==.4175
    assert all((v[5][1]<v[0][1])==(k>=3) for k,v in A.items())
    # The UI crops the long exact sweep to its informative central range.
    data=[{i:A[i] for i in range(-10,16)},{i:B[i] for i in range(400,601)}]
    template=read(HERE/"sinais.html").decode()
    assert template.count("__RUST_TABLES__")==1
    html=template.replace("__RUST_TABLES__",json.dumps(data,allow_nan=False,separators=(",",":")))
    assert all(a not in html for a in ["NaN","Infinity","http://","https://","file://","@import","url(","<iframe","fetch("])
    where.mkdir(mode=0o700,parents=True,exist_ok=True)
    out=where/"Sinais.html"
    with out.open("x",encoding="utf-8") as o:o.write(html)
    record=dict(artificial=True,settings=[len(q) for q in data],inputs=FILES,html=hashlib.sha256(out.read_bytes()).hexdigest())
    with (where/"sinais-fontes.json").open("x") as o:
        json.dump(record,o,sort_keys=True,indent=2)
        o.write("\n")
    print("two examples",record["settings"],"visible settings, all 1002 tables checked")

if __name__=="__main__":
    if len(sys.argv)!=2:raise RuntimeError("destination required")
    build(Path(sys.argv[1]))
