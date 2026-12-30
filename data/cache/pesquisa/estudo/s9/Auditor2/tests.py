"""Auditor: independent exact computation (fractions) and generation of the Lean test file. Nothing is copied from the Lean definitions: the memory is
recomputed from the whole archive with age weights, and the system is solved by Cramer's rule with Leibniz determinants.
usage: tests.py make | check <lean output>"""
import sys, json, random, itertools, ast
from fractions import Fraction as F
A='/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/s9/Auditor2/'; P='/home/samoradc/SamoraDC/RustWeatherML/'

def det(M):
    n=len(M); t=F(0)
    for p in itertools.permutations(range(n)):
        s=1
        for i in range(n):
            for j in range(i): s*=1 if p[j]<p[i] else -1
        x=F(s)
        for i in range(n): x*=M[i][p[i]]
        t+=x
    return t
def coef(p,g,days):
    """(I + sum g^age w v v') d = sum g^age w r v, by Cramer's rule"""
    n=len(days); M=[[F(int(i==j)) for j in range(p)] for i in range(p)]; b=[F(0)]*p
    for k,hours in enumerate(days):
        a=g**(n-1-k)
        for w,r,v in hours:
            for i in range(p):
                b[i]+=a*w*r*v[i]
                for j in range(p): M[i][j]+=a*w*v[i]*v[j]
    D=det(M); return [det([[b[i] if j==c else M[i][j] for j in range(p)] for i in range(p)])/D for c in range(p)]
def gain(c,day):
    if not day: return F(0)
    n=len(day); red=sum((abs(F(o)-y)-abs(F(m)-y) for o,m,y in day),F(0))/n; dis=sum((abs(F(o)-m) for o,m,y in day),F(0))/n
    return red/(c if c>dis else dis)
def certified(c,days):
    x=[gain(c,d) for d in days]; return sum(x,F(0)), sum(x,F(0))-6-F(3862943616,10**10)*sum((v*v for v in x),F(0))

def q(r,a=9,b=7): return F(r.randint(-a,a),r.randint(1,b))
def histories():
    r=random.Random(20261225); H=[]
    for p,D in ((1,3),(2,3),(3,2),(3,4),(2,5)):                                   # the five small random histories of the request
        H.append((p,F(r.randint(1,99),100),[[(abs(q(r)),q(r),[q(r) for _ in range(p)]) for _ in range(r.randint(0,4))] for _ in range(D)]))
    # corner cases: nothing yet, only empty days, no forgetting, total forgetting, zero weights, equal directions, huge and tiny weights, p = 0
    v=[F(1),F(2),F(-1)]
    H+=[(2,F(97,100),[]),(3,F(1,2),[[],[],[]]),(2,F(1),[[(F(1),F(3),[F(1),F(1)])]]*4),(2,F(0),[[(F(1),F(3),[F(1),F(1)])],[(F(2),F(-1),[F(0),F(5)])]]),
        (2,F(9,10),[[(F(0),F(3),[F(1),F(1)])]]),(3,F(9,10),[[(F(1),F(k),v) for k in range(5)]]),(3,F(99,100),[[(F(10**9),F(1,7),v),(F(1,10**9),F(5),[F(0),F(0),F(1)])]]),
        (0,F(1,2),[[(F(1),F(1),[])]]),(1,F(3,2),[[(F(1),F(1),[F(1)])]]*3)]
    for _ in range(60):                                                           # more random ones, up to p = 5
        p=r.randint(1,5); H.append((p,F(r.randint(0,100),100),[[(abs(q(r,30,20)),q(r,30,20),[q(r,30,20) for _ in range(p)]) for _ in range(r.randint(0,3))] for _ in range(r.randint(0,4))]))
    return H
def scoreboards():
    r=random.Random(7); B=[]
    B.append((F(50),[[(2130,2100,2085),(1990,2010,2015)],[(1500,1500,1420)],[],[(-120,-80,-95),(300,310,250),(0,5,3)]]))
    B.append((F(50),[]))
    B.append((F(100),[[(0,100,100)]]*27+[[(0,10000,0)]]*3))                       # losses above c are cut to one unit
    B.append((F(1,3),[[(0,0,7)],[(1,0,0)],[(0,1,0)]]))
    B.append((F(50),[[(0,50,50)]]*12))                                            # the best possible model
    for _ in range(40):
        s=r.choice((5,60,400)); B.append((F(r.randint(1,200),r.randint(1,3)),[[tuple(r.randint(-s,s) for _ in range(3)) for _ in range(r.randint(0,6))] for _ in range(r.randint(0,25))]))
    return B
f=lambda x:f'{x.numerator}/{x.denominator}'; L=lambda x:f'({x.numerator}/{x.denominator} : ℚ)' if x.denominator!=1 else f'({x.numerator} : ℚ)'
def tokens(H,B):
    t=[]
    for p,g,days in H:
        t.append(' '.join(['solve',str(p),f(g),str(len(days))]+[' '.join([str(len(h))]+[' '.join([f(w),f(e)]+[f(x) for x in v]) for w,e,v in h]) for h in days]))
    for c,days in B: t.append(' '.join(['gain',f(c),str(len(days))]+[' '.join([str(len(d))]+[f'{a} {b} {o}' for a,b,o in d]) for d in days]))
    return t
def lean_direct(H,B):
    """the five histories and the first five scoreboards written as Lean terms, so that `solve` and `certifiedGain` are also called directly"""
    s=[]
    for k,(p,g,days) in enumerate(H[:5]):
        hs='[' + ', '.join('['+', '.join(f'⟨⟨#[{", ".join(L(x) for x in v)}], rfl⟩, {L(w)}, {L(e)}⟩' for w,e,v in h)+']' for h in days)+']'
        s.append(f'#eval show IO Unit from do\n  let days : List (List (ObsQ {p})) := {hs}\n  IO.println s!"direct {k} {{match solve (runQ {L(g)} days) with | some d => " ".intercalate (d.toList.map fun (q : ℚ) => s!"{{q.num}}/{{q.den}}") | none => "none"}}"')
    for k,(c,days) in enumerate(B[:5]):
        ds='['+', '.join('['+', '.join(f'⟨{a}, {b}, {o}⟩' for a,b,o in d)+']' for d in days)+']'
        s.append(f'#eval show IO Unit from do\n  let days : List (List CaseZ) := {ds}\n  let g := certifiedGain {L(c)} days\n  let s := (days.map (gainQ {L(c)})).sum\n  IO.println s!"directgain {k} {{s.num}}/{{s.den}} {{g.num}}/{{g.den}}"')
    return '\n'.join(s)
H,B=histories(),scoreboards()
if sys.argv[1]=='make':
    ev=open(P+'formal/Formal/Evidence.lean',encoding='utf-8').read(); ex=open(P+'formal/Formal/Exact.lean',encoding='utf-8').read(); rf=open(P+'formal/Reference.lean',encoding='utf-8').read()
    cut=lambda t:'\n'.join(l for l in t.split('\n') if not l.startswith('import '))
    head='import Formal.Apprentice\n'+'\n'.join(l for l in ev.split('\n') if l.startswith('import '))+'\n'
    base=head+cut(ev)+'\n'+cut(ex); open(A+'Base.lean','w',encoding='utf-8').write(base)
    ax='\n'.join('#print axioms '+n for n in ('Evidence.gain_bounded','Evidence.exp_le_one_add','Evidence.lowerBound_valid','Evidence.false_promotion','Exact.runQ_correct','Exact.solve_correct','Exact.gainQ_correct','Exact.certifiedGain_le','Exact.certifiedGain_valid'))
    T='\n'.join('  '+json.dumps(t)+',' for t in tokens(H,B))
    open(A+'Tests.lean','w',encoding='utf-8').write(base+'\n'+ax+'\n\nsection Reader\n'+cut(rf).replace('def main : IO UInt32 := do','def mainCopy : IO UInt32 := do')+'\n'+lean_direct(H,B)+
        '\ndef questions : List String := [\n'+T.rstrip(',')+']\n#eval show IO Unit from do\n  let text := "\\n".intercalate questions\n  match answers.run (text.split Char.isWhitespace |>.toList.map (·.toString) |>.filter (· ≠ "")) with\n  | .ok (lines, rest) => for (k, l) in (List.range lines.length).zip lines do IO.println s!"answer {k} {l}"\n                         IO.println s!"unread tokens: {rest.length}"\n  | .error e => IO.println s!"ERROR {e}"\nend Reader\n')
    print('histories',len(H),'scoreboards',len(B))
else:
    out=open(sys.argv[2],encoding='utf-8').read().split('\n'); bad=0; n=0; none=0
    sol=[' '.join(f(x) for x in coef(p,g,d)) for p,g,d in H]; sco=[' '.join(f(x) for x in certified(c,d)) for c,d in B]; exp=sol+sco
    for l in out:
        w=l.split(' ')
        if w[0]=='direct': k=int(w[1]); got=' '.join(w[2:]); e=sol[k]
        elif w[0]=='directgain': k=int(w[1]); got=' '.join(w[2:]); e=sco[k]
        elif w[0]=='answer': k=int(w[1]); got=' '.join(w[2:]); e=exp[k]
        else: continue
        n+=1; none+=got=='none'; ok=got==e; bad+=not ok
        if not ok or w[0].startswith('direct'): print('OK ' if ok else 'DIFFERENT',w[0],k,'lean:',got[:160],'' if ok else 'python: '+e[:160])
    print('compared',n,'expected',10+len(exp),'different',bad,'answers "none"',none)
    for k in (2,4): print('scoreboard',k,'sum of gains',float(certified(*B[k])[0]),'guaranteed',float(certified(*B[k])[1]),'total change of the mean error in degrees',float(sum(sum(abs(a-o)-abs(b-o) for a,b,o in d)/len(d) for d in B[k][1]))/100)
