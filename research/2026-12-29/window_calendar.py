"""UTC arithmetic in Rust vs local civil dates and direct inequalities here.
No predictions, measured weather, or station metadata from other periods.
"""
from pathlib import Path
from collections import Counter,defaultdict
import datetime as dt
from zoneinfo import ZoneInfo
import csv,json,hashlib
import sys

CITIES=("sao_paulo rio_de_janeiro sao_jose_dos_campos campinas new_york "
        "los_angeles london berlin oslo tokyo shanghai chongqing nanjing dubai").split()
TIMEZONES=["America/Sao_Paulo"]*4+["America/New_York","America/Los_Angeles","Europe/London",
            "Europe/Berlin","Europe/Oslo","Asia/Tokyo"]+["Asia/Shanghai"]*3+["Asia/Dubai"]
START=dt.datetime(2025,9,28,tzinfo=dt.UTC)
STOP=dt.datetime(2026,2,1,tzinfo=dt.UTC)

def windows():
    day=dt.timedelta(days=1)
    for name,tz in zip(CITIES,TIMEZONES,strict=True):
        d=(START-day).replace(tzinfo=ZoneInfo(tz))
        while d<STOP:
            if d>=START and d+day<=STOP:
                first=int(d.timestamp()/3600)
                n=int(((d+day).timestamp()-d.timestamp())/3600)
                yield name,d.date().isoformat(),first,n
            d+=day

def main(p):
    rows={}
    with p.open(newline="") as f:
        for r in csv.DictReader(f):
            k=r["city"],r["date"],int(r["lead"]),r["mode"],int(r["delay"])
            assert k not in rows
            rows[k]=r
    count=len(rows)
    out=defaultdict(Counter)
    per_city=defaultdict(Counter)
    lengths=Counter()
    for name,date,first,n in windows():
        lengths[n]+=1
        for d in [1,2,3]:
            for mode,h in [("band",24*d-23),("strict",24*d)]:
                for delay in [0,5]:
                    key=(name,date,d,mode,delay)
                    r=rows.pop(key)
                    issue=first-h
                    assert (int(r["first"]),int(r["issue"]),int(r["length"]))==(first,issue,n)
                    def age(t):
                        permitted=[str(a) for a in range(1,4) if first+t-24*a+delay<=issue]
                        return permitted[0] if permitted else "-"
                    full="".join(map(age,range(n)))
                    after="".join(map(age,range(n,n+6)))
                    same=sum(first+t-24*d+delay<=issue for t in range(n))
                    assert (r["ages"],r["after"],int(r["same_offset_eligible"]))==(full,after,same)
                    group=f"{mode}.D{d}.margin{delay}"
                    for metric in [out[group],per_city[name+"."+group]]:
                        metric.update(windows=1,hours=n,no_column=full.count("-"),
                                      all_available=int("-" not in full),
                                      context_available=int("-" not in after),
                                      unchanged_column_eligible=same,
                                      older_column_needed=sum(ch not in (str(d),"-") for ch in full))
    assert not rows and count==sum(lengths.values())*12
    data=dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),pairs=count,
              civil_lengths=lengths,groups=out,by_city=per_city)
    text=json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    dest=p.with_suffix(".json")
    if dest.exists():assert dest.read_text()==text
    else:
        with dest.open("x") as f:f.write(text)
    print(count,dict(lengths))
    for key,row in out.items():
        print(key,*(row[k] for k in ["windows","hours","no_column","all_available","context_available","unchanged_column_eligible"]))

if __name__=="__main__":
    assert __debug__
    main(Path(sys.argv[1]))
