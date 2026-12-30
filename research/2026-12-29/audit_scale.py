"""No atmospheric observations. Independent integration and score oracle for note III."""
from pathlib import Path
from math import exp,erf,erfc,sqrt,pi,log,isclose,isfinite
import csv
import hashlib
import json

LOC=Path(__file__).resolve().parents[2]/"data/cache/r35/information-value"
C=1/sqrt(pi)
HARM=(sqrt(2)-1)*C

def normal(e,s):
    """Score form independent of the project's approximation to the normal cdf."""
    u=e/s
    fee=C*(1-sqrt(2)*exp(-u**2/2))
    return e*erf(u/sqrt(2))-s*fee,fee

def integral(f,a,b,tol,depth=28):
    """Adaptive Simpson integration on an interval of continuous integrands."""
    m=(a+b)/2
    x,y,z=f(a),f(m),f(b)
    old=(b-a)/6*(x+4*y+z)
    new=(b-a)/12*(x+4*f((a+m)/2)+2*y+4*f((m+b)/2)+z)
    if abs(new-old)<15*tol:return new+(new-old)/15
    assert depth>0
    return integral(f,a,m,tol/2,depth-1)+integral(f,m,b,tol/2,depth-1)

def score_integrals(e,s,t):
    """Integrate squared distance to the verifying step directly.
    Outside ±12 t, the difference of losses is bounded by twice the normal
    tail. If the observation is farther away, either score also includes the
    same unit-length tail contribution up to the observation.
    """
    def squared(sign,x,r):
        return (.5*erfc(sign*x/(r*sqrt(2))))**2
    cuts=sorted({-12*t,-3*t,-s,0.,s,3*t,12*t,min(12*t,max(-12*t,e))})
    vals=[]
    for scale in (s,t):
        v=max(0.,abs(e)-12*t)
        for a,b in zip(cuts,cuts[1:]):
            sign=-1 if a<e else 1
            v+=integral(lambda x:squared(sign,x,scale),a,b,1e-11)
        vals.append(v)
    return vals

def audit():
    if not __debug__:raise RuntimeError("checks required")
    path=LOC/"scale.csv"
    assert path.is_file() and not path.is_symlink()
    rows=list(csv.DictReader(path.read_text().splitlines()))
    edge=sqrt(log(2))
    probes=[0.,.01,.25,.5,1/sqrt(2),edge-1e-6,edge,edge+1e-6,.85,1,1.25,1.5,2.,4.,8.,15.,25.,50.]
    expected=[(s,s*(1+d),s*x*sig) for s in (.2,.5,1.,2.,10.) for d in (0.,.01,.1,.25,1.,3.)
              for x in probes for sig in (1,-1) if x!=0. or sig>0]
    assert len(rows)==len(expected)==1050
    errs=[]; integ=[]; intervals=[]; examples=[]
    for line,target in zip(rows,expected):
        s,t,e,cap,u,v,b,y,low,gain,high=map(float,line.values())
        assert all(isfinite(float(x)) for x in line.values())
        assert all(isclose(x,a,rel_tol=1e-14,abs_tol=1e-14) for x,a in zip((s,t,e),target))
        a,l=normal(e,s)
        c,r=normal(e,t)
        errs.extend(map(abs,[a-b,c-y,l-u,r-v,gain-(a-c),low-(t-s)*r,high-(t-s)*l]))
        assert cap>=(t-s)*HARM and gain>=-cap-1e-10
        assert low<=gain+1e-10 and gain<=high+1e-10
        if e==0:errs.append(abs(gain+(t-s)*HARM))
        if abs(abs(e/s)-edge)>1e-8:assert (u>0)==(abs(e/s)>edge)
        if s==1 and t in (1.1,1.25,4.):
            left,right=score_integrals(e,s,t)
            integ.extend([abs(left-b),abs(right-y),abs(left-right-gain)])
            intervals.append((s,t,e))
        if s==1. and t==1.25 and e in (0.,.85,1.,2.,4.):
            examples.append({key:float(x) for key,x in line.items()})
    assert len(intervals)==105 and len(examples)==5
    assert max(errs)<1e-8 and max(integ)<1e-8
    assert examples[1]["label_base"]>0 and examples[1]["gain"]<0
    obj=dict(mode="analytic_artificial_grid",release=False,previous_weather_used=False,rows=len(rows),
             direct_integrations=2*len(intervals),max_grid_error=max(errs),max_integral_error=max(integ),
             harm=HARM,edge=edge,examples=examples,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with (LOC/"scale.json").open("x") as out:
        json.dump(obj,out,indent=2,sort_keys=True,allow_nan=False)
        out.write("\n")
    print(len(rows),"settings",2*len(intervals),"integrals",max(errs),max(integ))
    print("extremes",HARM,edge,"counterexample",examples[1]["gain"])

if __name__=="__main__":audit()
