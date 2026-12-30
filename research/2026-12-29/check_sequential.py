"""Rational and calendar oracle for the future-only, two-system monitor.

All files are manufactured here. No meteorological archive is read.
Usage: python3 -I -B check_sequential.py /path/to/forecast-audit /new/directory
"""
from fractions import Fraction as Q
from random import Random
from pathlib import Path
import csv
import io
import json
import subprocess
import sys

D=86400
T=10**10
U=10**6
S=10*D
PRICE=Q(1931471808,T)
PERIODS=(24,48,72)
PLAN="plan\treference\tchallenger\tregistered\tfirst_valid\tdays\tradius\tfloor\tk\tseries"
MODEL="model\tseries\tissued\tvalid\treceived\tsealed\tmedian"
READ="series\tvalid\tobserved\tobserved_received"
NAMES=("campaign","reference","challenger","readings")

def scale(z):
    return ("-" if z<0 else "") + f"{abs(z)//U}.{abs(z)%U:06d}"

def generate(demo,days,k,seed=20991):
    random=Random(seed)
    floor=U if demo else 345678
    radius=U//2 if demo else 123457
    series=[7] if demo else [2,7,18,204]
    header=f"Study1\tP\tQ\t1\t{S}\t180\t{scale(radius)}\t{scale(floor)}\t{k}\t"+",".join(map(str,series))
    lines=[[PLAN,header],[header,MODEL],[header,MODEL],[header,READ]]
    ans=[]
    bound=-Q(46060+6932*k,1000)
    tick=int(bound*T)
    above=0
    max_drop=Q(0)
    for day in range(days):
        start=S+day*D
        gain=obs0=obs1=unknown=distance=0
        for h in range(24):
            when=start+h*3600
            for site in series:
                if demo:
                    z=20*U
                    a=[19*U,21*U,22*U]
                    b=[21*U,19*U,21900000]
                    if h==23: z=None
                else:
                    z=None if day==10 or random.randrange(13)==0 else random.randint(-10*U,40*U)
                    a=[random.randint(-60*U,60*U) for _ in PERIODS]
                    b=[random.randint(-60*U,60*U) for _ in PERIODS]
                    if day%9==0: b=a.copy()
                    if day%17==1 and z is not None: b=[z,z,z]
                    if day%17==2 and z is not None: a=[z,z,z]
                    if day==3 and h==4:
                        a=[-U*U,U*U,U*U]
                        b=[U*U,-U*U,-U*U]
                    if day==4: b=[v+random.randint(-150000,150000) for v in a]
                for j,lead in enumerate(PERIODS):
                    issue=when-3600*lead
                    for m,model,value in [(1,"P",a[j]),(2,"Q",b[j])]:
                        lines[m].append(f"{model}\t{site}\t{issue}\t{when}\t{issue-60}\t{issue-1}\t{scale(value)}")
                knots=set(a+b)
                if z is None:
                    unknown+=1
                    lines[3].append(f"{site}\t{when}\tNA\tNA")
                else:
                    receipt=when+(D if (demo or h%8==0) else random.randrange(D+1))
                    lines[3].append(f"{site}\t{when}\t{scale(z)}\t{receipt}")
                    l,r=z-radius,z+radius
                    knots={v for v in knots if l<=v<=r}|{l,r}
                    obs0+=sum(abs(v-z) for v in a)
                    obs1+=sum(abs(v-z) for v in b)
                distance+=sum(abs(x-y) for x,y in zip(a,b))
                gain+=min(sum(abs(x-y)-abs(w-y) for x,w in zip(a,b)) for y in knots)
        total=72*len(series)
        denom=max(total*floor,distance)
        above+=int(distance>total*floor)
        x=Q(gain,denom)
        assert -1<=x<=1
        exact=x-2*PRICE*x**2
        bound+=exact
        g=Q((T*x).__floor__(),T)
        add=(T*(g-2*PRICE*g**2)).__floor__()
        drop=exact-Q(add,T)
        assert 0<=drop<Q(3,T)
        max_drop=max(max_drop,drop)
        tick+=add
        assert 0<=bound-Q(tick,T)<Q(3*(day+1),T)
        ans.append([start,start+2*D,total,unknown,obs0,obs1,distance,gain,denom,above,add,tick])
    return lines,ans,max_drop

def files(dest,lines):
    out=[dest/(name+".tsv") for name in NAMES]
    for name,content in zip(out,lines):
        name.write_text("\n".join(content)+"\n")
    return out

def execute(exe,dest,lines,days,ok=True):
    p=subprocess.run([str(exe),"sequential",str(S+(days+1)*D),*files(dest,lines)],
                     text=True,capture_output=True,timeout=90)
    if not ok:
        assert p.returncode>0 and not p.stdout and p.stderr
        return p.stderr.strip()
    assert p.returncode==0 and not p.stderr,p.stderr
    assert p.stdout.startswith("# robust normalized")
    return p.stdout

def test(exe,dest):
    dest.mkdir(mode=0o700)
    rows=[]
    for n,k in [(1,0),(96,0),(30,1),(11,2),(13,32)]:
        out=dest/f"n{n}k{k}"
        out.mkdir()
        data,expected,error=generate(n==1,n,k)
        got=execute(exe,out,data,n)
        assert f" alpha=1/{20<<k} " in got
        scored=[list(map(int,row)) for row in csv.reader(io.StringIO(got),delimiter="\t") if row[0].isdigit()]
        assert scored==expected
        (out/"result.tsv").write_text(got)
        rows.append(dict(days=n,k=k,largest_rounding_gap=float(error),prefixes=len(scored),
                         forecasts_each=sum(v[2] for v in scored),missing=sum(v[3] for v in scored)))
        if n==96:
            partial,_,_=generate(False,19,k)
            sub=dest/"prefix"
            sub.mkdir()
            first=execute(exe,sub,partial,19)
            assert first.splitlines()[3:]==got.splitlines()[3:22]
            problems=dest/"negative"
            problems.mkdir()
            failures={}
            def reject(name,index,change,days=96):
                clone=[part.copy() for part in data]
                change(clone[index])
                assert clone!=data
                failures[name]=execute(exe,problems,clone,days,False)
            for i in [1,2,3]:
                reject("duplicate_"+str(i),i,lambda v:v.insert(4,v[3]))
                reject("drop_last_"+str(i),i,lambda v:v.pop())
                reject("extra_"+str(i),i,lambda v:v.append(v[-1]))
                reject("swap_"+str(i),i,lambda v:v.__setitem__(slice(5,7),v[5:7][::-1]))
            def col(r,j,value):
                def mutate(v):
                    f=v[r].split("\t")
                    f[j]=value(f) if callable(value) else value
                    v[r]="\t".join(f)
                return mutate
            reject("registered_after_issue",0,col(1,3,str(S-3*D)))
            reject("allocation",2,col(0,8,"1"))
            reject("new_radius",0,col(1,6,"0.5"))
            reject("new_series",0,col(1,9,"2,7"))
            reject("system",2,col(2,0,"P"))
            reject("cutoff",1,col(4,5,lambda f:f[2]))
            reject("future_input",2,col(3,4,lambda f:f[2]))
            reject("invalid_marker",3,col(8,3,"not-a-time"))
            reject("forecasts_in_future",2,lambda v:v.pop(),19)
            reject("late",3,col(2,3,lambda f:str(int(f[1])+D+1)))
            reject("hidden_early",3,col(2,3,lambda f:str(int(f[1])-1)))
            reject("not_finite",2,col(18,6,"NaN"))
            reject("off_grid",2,col(14,6,"1.0000001"))
            assert len(failures)==25
            (dest/"rejections.json").write_text(json.dumps(failures,indent=2)+"\n")
    cost=lambda k:Q(46060+6932*k,1000)
    one=1-2*PRICE
    perfect={k:int(cost(k)//one)+1 for k in [0,1,2,3,4,8,32]}
    assert perfect[0]==76
    summary=dict(examples=rows,all_prefixes=sum(a["prefixes"] for a in rows),negative=len(failures),
                 future_prefix=19,best_case_days=perfect,three_day_wrong_at_four=int(Q(3506,100)//one)+1)
    (dest/"review.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary))

if __name__=="__main__":
    assert __debug__ and len(sys.argv)==3
    test(Path(sys.argv[1]).resolve(),Path(sys.argv[2]))
