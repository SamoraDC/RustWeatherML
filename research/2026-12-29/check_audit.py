"""Two zero-data examples. Score files without training or invoking either model."""
import csv
from decimal import Decimal as D, ROUND_HALF_UP
from fractions import Fraction as Q
from pathlib import Path
import sys


def records(p):
    with p.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def read(a):
    fields=["q025","q10","median","q90","q975"]
    return [[Q(D(r[x]).quantize(D("0.000001"),rounding=ROUND_HALF_UP)) for x in fields] for r in a]


def losses(q,y):
    def interval(l,u,alpha):
        return u-l+2/alpha*(max(0,l-y)+max(0,y-u))
    ae=abs(q[2]-y)
    w=ae/2+interval(q[1],q[3],Q(1,5))/10+interval(q[0],q[4],Q(1,20))/40
    return ae,w*Q(2,5)


def check(left,right,targets,answer):
    expected={}
    assert len(left)==len(right)==len(targets)==3
    for metric,loss in enumerate(["mae","wis"]):
        low=middle=high=0
        for a,b,t in zip(left,right,targets,strict=True):
            # Each row in these bundled examples has its own reading.
            y=Q(t["observed"])
            l,r=y-Q(1,2),y+Q(1,2)
            def diff(v):
                return losses(a,v)[metric]-losses(b,v)[metric]
            candidates=[diff(z) for z in [l,r,*a,*b] if l<=z<=r]
            low+=min(candidates)
            middle+=diff(y)
            high+=max(candidates)
        expected[loss]=[x/len(targets) for x in [low,middle,high]]
    got={}
    for line in answer.read_text().splitlines():
        if line.startswith("advantage\t"):
            _,loss,*cols=line.split("\t")
            assert len(cols)==7 and loss not in got
            got[loss]=[Q(int(n),int(cols[6])) for n in cols[3:6]]
            assert max(abs(v-Q(w)) for v,w in zip(got[loss],cols[:3],strict=True))<=Q(1,2*10**12)
    assert got==expected,(expected,got)
    print(answer.name,"exact match",6)


if __name__=="__main__":
    assert __debug__
    work=Path(sys.argv[1])
    root=Path("examples")
    targets=records(root/"readings.tsv")
    assert len({(t["series"],t["valid"]) for t in targets})==len(targets)
    ref=read(records(root/"reference.tsv"))
    candidate=read(records(root/"challenger.tsv"))
    outside=read(records(Path(sys.argv[2])))
    for l,r,out in [(ref,candidate,"demo"),(ref,outside,"shared"),(outside,outside,"same")]:
        check(l,r,targets,work/(out+".tsv"))
