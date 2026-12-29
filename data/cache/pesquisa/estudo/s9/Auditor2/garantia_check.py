"""Auditor: the function `certificado` of s8/garantia.py (the program that prints numbers today) against the independent formula of tests.py, on synthetic arrays with missing readings.
Only the text of the function is used; no project data is opened."""
import ast, random, numpy as np
from fractions import Fraction as Fr
A='/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/'
src=open(A+'s8/garantia.py').read(); t=ast.parse(src); ns={'np':np,'Fr':Fr}
for n in t.body:
    if isinstance(n,ast.FunctionDef) or (isinstance(n,ast.Assign) and n.targets[0].id=='c100'): exec(compile(ast.Module([n],[]),'garantia','exec'),ns)
g={}; exec(compile(open(A+'s9/Auditor2/tests.py').read().split("H,B=histories()")[0],'tests','exec'),g)
rng=np.random.default_rng(3); bad=0; n=0
for k in range(30):
    C,D,L=rng.integers(1,4),rng.integers(1,9),3; o=rng.normal(20,5,(C,24*D,1))*np.ones(3); v=o+rng.normal(0,1.5,(C,24*D,L)); m=o+rng.normal(0,1.2,(C,24*D,L))
    o=np.where(rng.random((C,24*D,1))<rng.choice([0,.3,.97]),np.nan,o); m=np.where(rng.random(m.shape)<.05,np.nan,m)
    out=ns['certificado'](v,m,o,int(rng.integers(10,120)) if k else 50); c=None
    # same cases, day by day, all leads together
    cc=lambda x:int(np.round(100*x)); days=[]
    for d in range(D):
        s=slice(24*d,24*d+24); days.append([(cc(a),cc(b),cc(y)) for a,b,y in zip(v[:,s].ravel(),m[:,s].ravel(),o[:,s].ravel()) if np.isfinite(a) and np.isfinite(b) and np.isfinite(y)])
    # recover the c that was used
    rng2=None
    for c in range(10,120):
        if g['certified'](Fr(c),days)[0]==out[-1][1]: break
    for T,S,G in out:
        e=g['certified'](Fr(c),days[:T]); n+=1; bad+=(e!=(S,G))
print('days compared',n,'different',bad)
