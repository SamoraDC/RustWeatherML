"""Exact comparison of the draft Reference.lean with independent Python (functions of the second auditor: archive recomputed with age weights, Cramer's rule).
usage: reader_test.py make | check output"""
import sys
from fractions import Fraction as F
W='/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/s13/evidence/work/'
argv=sys.argv; g={}; sys.argv=['x','none']
exec(compile(open('/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/s9/Auditor2/tests.py',encoding='utf-8').read().split("if sys.argv[1]=='make'")[0],'tests','exec'),g); sys.argv=argv
H,B,f=g['H'],g['B'],g['f']; K=[F(3),F('7.38'),F('12.29'),F('17.53')]
T=g['tokens'](H,B); want=[' '.join(f(x) for x in g['coef'](p,k,d)) for p,k,d in H]+[' '.join(f(x) for x in g['certified'](c,d)) for c,d in B]
for c,days in B:
    x=[g['gain'](c,d) for d in days]; S=sum(x,F(0)); V=sum((v*v for v in x),F(0)); up=sum(1 for d in days if d and sum(abs(F(a-b)) for a,b,_ in d)/len(d)>c)
    for d in range(4): T.append(T[len(H)+B.index((c,days))].replace('gain',f'issued {d}',1)); want.append(f"{f(S)} {f(S-2*K[d]-F('0.3862943616')*V)} {up}")
bad=[('solve 1 1/2 1 1 -3/64 1 1','negative weight: -3/64'),('solve 1 -1/2 0','negative forgetting factor: -1/2'),('solve 1 1/0 0','zero denominator: 1/0'),('solve 1 1/2 1 1 1/0 1 1','zero denominator: 1/0'),('solve 1 1/2 1 1 1 1 0/0','zero denominator: 0/0'),
 ('gain 0 0','c must be above 0: 0'),('gain -50 1 1 0 10 10','c must be above 0: -50'),('issued 3 0 0','c must be above 0: 0'),('issued 4 50 0','forecasts issued more than 3 days before are not covered: 4'),('issued -1 50 0','negative count: -1'),('solve -1 1/2 0','negative count: -1'),
 ('gain 50 -1','negative count: -1'),('gain 50 1 1 0 10','unexpected end of input'),('gain 50 1 1 0 10 1/2','not an integer: 1/2'),('solve 1 x 0','not a number: x'),('solve 1 1/-2 0','not a number: 1/-2'),('win 1','unknown question: win'),('gain 50 1 1 0 10 10 7','unknown question: 7')]
if argv[1]=='make':
    open(W+'cases.txt','w').write('\n'.join(T+[q for q,_ in bad])+'\n'); r=open(W+'Reference.lean',encoding='utf-8').read().replace('import Formal.Exact','import Draft.Exact').replace('def main : IO UInt32','def mainCopy : IO UInt32'); assert 'mainCopy' in r
    r+='''
#eval show IO Unit from do
  for line in (← IO.FS.lines "%scases.txt") do
    match reply line with
    | .ok lines => IO.println s!"= {"|".intercalate lines}"
    | .error e => IO.println s!"= ERROR {e}"
'''%W
    open(W+'gen/ReaderTest.lean','w',encoding='utf-8').write(r); print(len(T),'questions with an independent answer,',len(bad),'that must be refused')
else:
    L=[l[2:] for l in open(argv[2],encoding='utf-8').read().split('\n') if l.startswith('= ')]; E=want+['ERROR '+e for _,e in bad]; assert len(L)==len(E),(len(L),len(E))
    D=[(q,l,e) for q,l,e in zip(T+[q for q,_ in bad],L,E) if l!=e]; print('compared',len(E),'different',len(D),'answers none',L.count('none'))
    for d in D[:10]: print(d)
