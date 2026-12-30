"""Verify two versions of probability-flux with independent Decimal CDF interpolation.

All reference arguments are the actual binary64 values read by the library.
The grid exercises the public reader, the API and mathematical underflow.
"""
from collections import defaultdict
import csv
from decimal import Decimal as D, getcontext
from functools import lru_cache
import json
import re
from pathlib import Path
import sys

getcontext().prec=390
getcontext().Emin=-999999
getcontext().Emax=999999
ROOT=Path(__file__).resolve().parents[2]/"data/cache/r35"
def val(x):
    return D.from_float(float(x))
@lru_cache(maxsize=None)
def g(y,a):
    return 1/(1+(-y/a).exp())
def interpolate(t,u):
    r=20*u
    i=min(int(r),19)
    return (1-r+i)*t[i]+(r-i)*t[i+1]
def summary():
    return dict(n=0,absolute=0.,relative=0.,zeros_normal=0,bound=0,failures=0,tail_tested=0,
                tail_error=0.,subnormal=0,zeros_subnormal=0,below_rounding=0,wrong_positive=0)
def check(b,v,p,tail,ref=None):
    assert v.is_finite() and 0<=v<=1
    assert 0 <= p <= 1
    b["n"]+=1
    err=abs(v-p)
    b["absolute"]=max(b["absolute"],float(err))
    failed=err>D("1e-13")
    if p<HALF:
        b["below_rounding"]+=1
        b["wrong_positive"]+=int(v!=0)
    elif p<MIN:
        b["subnormal"]+=1
        b["zeros_subnormal"]+=int(v==0)
    else:
        rel=float(err/p)
        b["relative"]=max(b["relative"],rel)
        b["zeros_normal"]+=int(v==0)
        if v==0:
            failed=True
        if tail and D("1e-300")<=p<=D("1e-12"):
            b["tail_tested"]+=1
            b["tail_error"]=max(b["tail_error"],rel)
            failed|=rel>1e-11
    if ref is not None and ref>=MIN:
        # The measured slope is compared to the limits for an admitted profile.
        if not D("0.09999999989")*ref<=v<=D("1.90000000011")*ref:
            b["bound"]+=1
            failed=True
    b["failures"]+=int(failed)
    return failed

HALF=D(2)**-1075
MIN=D(2)**-1022
def constants(path):
    # Check each high/low split in the implementation, including the middle cell.
    text=path.read_text()
    block=text.split("const LOGIT:",1)[1].split("= [",1)[1].split("];",1)[0]
    found=re.findall(r"\(([^,]+),\s*([^,]+)\)",block)
    assert len(found)==10
    for i,(a,b) in enumerate(found,1):
        exact=(D(i)/(20-i)).ln()
        hi=float(exact)
        lo=float(exact-D(hi))
        assert float(a)==hi and float(b)==lo

def run(key,path=None):
    base=ROOT/("numeric-"+key) if path is None else Path(path)
    if key!="030":
        crate=Path(__file__).resolve().parent.parent
        if not (crate/"src/distribution.rs").exists():
            crate=ROOT.parents[2]/"crates/probability-flux"
        constants(crate/"src/distribution.rs")
    rows=defaultdict(summary)
    peak=0.
    count=0
    profiles=set()
    examples=[]
    with (base/"cases.csv").open() as src:
        for kind,case,*args in csv.reader(src):
            if kind=="P":
                a,*knots=map(val,args)
                assert a>0 and len(knots)==21 and knots[0]==0 and knots[-1]==1
                assert all(l<h for l,h in zip(knots,knots[1:]))
                assert case not in profiles
                profiles.add(case)
                last=case
                lower=None
                continue
            assert case==last
            if kind=="Q":
                p,y,back=map(val,args)
                if lower is not None:
                    assert y>lower
                lower=y
                truth=1-interpolate(knots,g(y,a))
                peak=max(peak,float(abs(back-p)/p),float(abs(truth-p)/p))
                count+=1
                continue
            l,h,v,s=map(val,args)
            assert l<h
            u,w=g(l,a),g(h,a)
            lo,hi=interpolate(knots,u),interpolate(knots,w)
            test=(kind=="G" and (l>=4*a or h<=-4*a))
            wrong=check(rows[kind+"_mass"],v,hi-lo,test,w-u)
            wrong|=check(rows[kind+"_exceed"],s,1-lo,test,1-u)
            if wrong and (len(examples)<6 or (case=="0" and l==40 and h==41)):
                examples.append([kind,case,float(l),float(h),float(v),float(hi-lo),float(s),float(1-lo)])
    assert len(profiles)==5
    assert all(rows[k+"_mass"]["n"]>=100 for k in "GTAK")
    assert rows["G_mass"]["tail_tested"]>50 and rows["G_exceed"]["tail_tested"]>50
    assert count==(0 if key=="030" else 1500)
    fail=sum(m["failures"] for m in rows.values())+int(peak>1e-11)
    out=dict(digits=getcontext().prec,grid=rows,examples=examples,failures=fail,profiles=len(profiles),
             inverse_cases=count,maximum_inverse_relative=peak)
    with (base/"review.json").open("x") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")
    for k,v in rows.items():
        print(k,"n",v["n"],"normal_zero",v["zeros_normal"],"outside",v["bound"],"failed",v["failures"],
              "abs",v["absolute"],"rel",v["relative"],"tail",v["tail_error"])
    print("failures",fail,"inverse",count,peak)
    if key!="030":
        assert fail==0

if __name__=="__main__":
    assert __debug__ and str.isalnum(sys.argv[1])
    assert len(sys.argv) in (2,3)
    run(*sys.argv[1:])
