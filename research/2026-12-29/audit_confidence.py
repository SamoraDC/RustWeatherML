"""Rational check of a warning with no marginal information on temperature."""
from pathlib import Path
from fractions import Fraction as R
import csv
import io
import json
import hashlib

LOC=Path(__file__).resolve().parents[2]/"data/cache/r35/information-value"
CSV=LOC/"confidence.csv"
BASE=R(7,10)
D=R(1,20)
WEIGHTS={"unchanged":(0,0),"neutral":(1,1),"always_small":(R(1,4),R(1,4)),
         "same_mean":(R(1,8),R(1,8)),"uniform_exact":None,
         "notice":(0,R(1,4)),"opposite":(R(1,4),0)}
COLUMNS=["mae","crps","within_one","worst","crps_on_base_failures","mean_neutral_weight","changed_point"]

def cap(d,name):
    # Conditional law, probabilities sum to one. No observed trials or fitted parameters.
    def law(p):return [(20,1-p),(22,p)]
    amount=WEIGHTS[name]
    score=mae=ref_fail=changed=R(0)
    for direction in (-1,1):
        for flag in (0,1):
            actual=BASE+(1-2*flag)*d
            truth=law(actual if direction==1 else 1-actual)
            doses=[amount[flag]] if amount else [R(0),R(1,4)]
            for dose in doses:
                dose=R(dose)
                conf=BASE*(1-dose)+dose/2
                pred=law(conf if direction==1 else 1-conf)
                point=min(pred,key=lambda q:sum(abs(q[0]-a)*b for a,b in pred))[0]
                prior=21+direction
                dispersion=sum(abs(x-y)*p*q for x,p in pred for y,q in pred)/2
                for y,p in truth:
                    mass=p/(4*len(doses))
                    score_y=sum(abs(x-y)*q for x,q in pred)-dispersion
                    score+=mass*score_y
                    mae+=mass*abs(point-y)
                    changed+=mass*(point!=prior)
                    ref_fail+=mass*score_y*(y!=prior)
    return [mae,score,1-mae/2,R(2),ref_fail/(1-BASE),sum(map(R,amount))/2 if amount else R(1,8),changed]

def verify():
    if not __debug__:raise RuntimeError("asserts required")
    assert CSV.is_file() and not CSV.is_symlink()
    raw=CSV.read_bytes()
    rows=list(csv.DictReader(io.StringIO(raw.decode("ascii"))))
    assert len(rows)==61*7
    actual={}
    for row in rows:
        diff=int(row["difference"])
        name=row["policy"]
        assert -30<=diff<=30 and name in WEIGHTS
        group=actual.setdefault(diff,{})
        assert name not in group
        target=cap(R(diff,100),name)
        assert all(isinstance(z,R) for z in target)
        assert all(abs(R(row[k])-z)<=R(1,2_000_000_000) for k,z in zip(COLUMNS,target))
        group[name]=target
    for diff,g in actual.items():
        assert len(g)==len(WEIGHTS)
        # Each warning state averages the same two directions. Conditional residuals differ.
        prop=BASE-R(diff,100)
        assert (prop+1-prop)/2==R(1,2) and (prop+BASE+R(diff,100))/2==BASE
        assert g["unchanged"][1]-g["notice"][1]==2*D*R(diff,100)-D**2
        assert g["unchanged"][0]==g["notice"][0] and g["notice"][-1]==0
    summary=dict(mode="designed_example",release=False,previous_weather_used=False,
                 sha256=hashlib.sha256(raw).hexdigest(),cases=400,distributions=len(rows),
                 choice="notice",difference_pp=5,
                 forecast_outcomes={k:dict(zip(COLUMNS,map(float,v))) for k,v in actual[5].items()},
                 crps_gain=float(100*(1-actual[5]["notice"][1]/actual[5]["unchanged"][1])),
                 first_improvement_pp=min(d for d,g in actual.items() if g["notice"][1]<g["unchanged"][1]))
    with (LOC/"confidence.json").open("x") as f:
        json.dump(summary,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    print("verified",len(rows),"rows, first gain at",summary["first_improvement_pp"],"pp on the integer grid")
    print("gain in constructed example",summary["crps_gain"])

if __name__=="__main__":verify()
