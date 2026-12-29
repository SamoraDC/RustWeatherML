"""Auditor: start date chosen after seeing the data, restarts, c chosen after seeing the data. Exact dynamic programming; the models are equally good (true advantage 0)."""
import numpy as np
P2=0.1931471808
exec(open('/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/s9/Auditor2/errors.py').read().split("fmt=lambda")[0])
fmt=lambda o:', '.join(f'{100*v:.2f} % by day {k}' for k,v in o.items())
def best_start(eps,T,marks):
    """P(for some start s and some end t <= T the bound computed on days s..t is >= 0)"""
    p=1/(1+eps); up=eps-2*P2*eps*eps; dn=-1-2*P2; st={(0,0):1.}; dead=0.; out={}
    for t in range(1,T+1):
        nw={}
        for (g,b),q in st.items():
            for s,r in ((1,p),(0,1-p)):
                k=(g+s,b+1-s); w=k[0]*up+k[1]*dn
                if w>=6: dead+=q*r; continue
                if w<=0: k=(0,0)
                nw[k]=nw.get(k,0.)+q*r
        st=nw
        if t in marks: out[t]=dead
    return out
print('4. start date chosen after seeing the data (best window ending today)')
print('   fair coin                    ',fmt(best_start(1.,3650,(100,365,730,1825,3650))))
for e in (.2,.05): print(f'   +{e} almost always, -1 rarely ',fmt(best_start(e,3650,(100,365,730,1825,3650))))
print('5. the scoreboard is started again after every N days without success (rare-disaster example, +0.05)')
one=coin(2400,.05,1,(365,730)); 
for N in (365,730): print(f'   N={N}: one attempt {100*one[N]:.2f} %, five attempts {100*(1-(1-one[N])**5):.2f} %, twenty {100*(1-(1-one[N])**20):.2f} %')
print('6. c chosen after seeing the data (disagreement of constant size d, c = d/r, best r in (0,1])')
ls=[(r/2,P2*r*r) for r in np.linspace(.01,1,100)]
print('   fair coin                    ',fmt(coin(4000,1.,1,(365,1000),3.0,True,ls)))
print('7. smallest steady gain that a window of N days can ever certify, in units of c (no noise at all):')
for N in (10,30,91,182,365,1000):
    x=[r for r in np.linspace(.0001,1,10000) if N*(r-2*P2*r*r)>=6]; print(f'   N={N}: {x[0] if x else None}')
