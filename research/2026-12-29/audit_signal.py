"""Independent audit of the constructed two-point example. Uses no weather files."""
from fractions import Fraction as R
from pathlib import Path
import ast
import csv
import hashlib
import json
import re

LOCATION=Path(__file__).resolve().parents[2]/"data/cache/r35/information-value"
SOURCE=LOCATION/"example.csv"
N=2000
EVENTS=940
FLAGS=994
P=R(47,100)
D=R(1,10)
DELTA=R(87,100)-P
C=D*FLAGS/N

def one(p,y):
    # Use E|X-y| - E|X-X'|/2 for the three relevant pair distances.
    law=[(20,1-p),(22,p)]
    point=min(law,key=lambda pair:sum(b*abs(a-pair[0]) for a,b in law))[0]
    diff=sum(q*abs(x-y) for x,q in law)
    diversity=sum(q*r*abs(x-u) for x,q in law for u,r in law)/2
    ae=abs(y-point)
    good=int(ae<=1)
    return [R(ae),diff-diversity,R(good),R(ae),R(ae>abs(20-y)),R(ae<abs(20-y)),(p-P)/DELTA]

def cells(off,on):
    return [one(P+DELTA*o,y) for o in [off,on] for y in [20,22]]
def table(values,count):
    n=[N-EVENTS-FLAGS+count,EVENTS-count,FLAGS-count,count]
    assert min(n)>=0 and sum(n)==N
    result=[sum(p*v for p,v in zip(n,c))/N for c in zip(*values)]
    result[3]=max(v[3] for v,number in zip(values,n) if number)
    return result

def audit():
    if not __debug__:raise RuntimeError("checks disabled")
    assert not SOURCE.is_symlink() and SOURCE.is_file()
    raw=SOURCE.read_bytes()
    lines=raw.decode("ascii").splitlines()
    observations=list(csv.DictReader(lines[:-2]))
    labels=lines[0].split(",")[1:]
    assert labels==["mae","crps","within_one","worst","harmed","rescued","mean_weight"]
    f=table(cells(0,0),517)
    g=table(cells(1,1),517)
    uniform=table(cells(C,C),517)
    small=table(cells(D,D),517)
    inputs=cells(0,D)
    selected=table(inputs,517)
    # Draw a uniformly random subset of fixed size, then average over it.
    # Worst error is always 2. Even flagging every hot case would force at least one false alarm.
    chance=[(FLAGS*b+(N-FLAGS)*a)/N for a,b in zip(f,small)]
    outcomes=dict(unchanged=f,always_full=g,always_small=small,same_mean=uniform,
                  uniform_exact=chance,weak_signal=selected,reversal=table(inputs,417))
    assert [r["policy"] for r in observations]==list(outcomes)
    for r in observations:
        assert all(R(r[k])==goal for k,goal in zip(labels,outcomes[r["policy"]]))
    row=re.fullmatch(r"# tables=(\d+),first_hits=(.*)",lines[-2])
    assert row
    thresholds=ast.literal_eval(re.sub(r"Some\((\d+)\)",r"\1",row[2]))
    trials=range(max(0,FLAGS+EVENTS-N),min(FLAGS,EVENTS)+1)
    assert len(trials)==int(row[1])
    first=[None]*6
    for h in trials:
        a,b,*_=table(inputs,h)
        ma=200*a<=199*f[0]
        cr=200*b<=199*f[1]
        for i,ok in enumerate([b<uniform[1],b<f[1],a<f[0],cr,ma,ma and cr]):
            if ok and first[i] is None:first[i]=h
    assert first==thresholds
    record=re.fullmatch(r"# units=(\d+),information=(\d+),variation=(\d+)",lines[-1])
    assert record
    units,signal,excess=map(int,record.groups())
    assert R(signal,units)==chance[1]-selected[1]
    assert R(excess,units)==chance[1]-uniform[1]
    assert R(signal-excess,units)==uniform[1]-selected[1]
    assert g[0]>f[0] and g[1]>f[1] and selected[0]<f[0] and selected[1]<f[1]
    assert max(x[3] for x in outcomes.values())==min(x[3] for x in outcomes.values())==2
    assert selected[4]>0 and selected[-1]==C==chance[-1]==uniform[-1]
    names=["beats_constant_crps","beats_base_crps","beats_base_mae","half_crps","half_mae","half_both"]
    summ={k:dict(zip(labels,map(float,v))) for k,v in outcomes.items()}
    obj=dict(mode="designed_example",release=False,previous_weather_used=False,
             input_sha256=hashlib.sha256(raw).hexdigest(),tables=len(trials),total=N,activations=FLAGS,
             forecast_outcomes=summ,thresholds={k:dict(hits=x,accuracy=(N-FLAGS-EVENTS+2*x)/N)
                for k,x in zip(names,first)},information=float(R(signal,units)),variation=float(R(excess,units)),
             gains={k:float(100*(1-selected[i]/f[i])) for i,k in enumerate(["mae","crps"])})
    with (LOCATION/"audit.json").open("x") as out:
        json.dump(obj,out,allow_nan=False,sort_keys=True,indent=2)
        out.write("\n")
    print("checked",len(trials),"tables and all",len(outcomes),"policies")
    print("thresholds",first,"gains",obj["gains"])

if __name__=="__main__":
    audit()
