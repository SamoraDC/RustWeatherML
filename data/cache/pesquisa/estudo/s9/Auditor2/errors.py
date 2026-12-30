"""Auditor: how often is the printed bound wrong when the assumptions are bent? Probabilities by dynamic programming over all paths (no simulation).
The two models are EQUALLY good in every example (true advantage 0 on every day), so any day with a bound >= 0 is a false promotion.
Program constants: bound(t) = S - 2 (3 + 0.1931471808 V)."""
import numpy as np, math
P2=0.1931471808
def hit(T,step,cross,period=1):
    """walk on (number of good days/blocks g, number of blocks n); cross(g,n,day_in_block,sign)->bool. Returns P(some crossing up to day T) at chosen days."""
def coin(T,eps=1.0,block=1,marks=(),log20=3.0,post=False,ls=None):
    """gain = +eps with probability 1/(1+eps), -1 otherwise (mean 0). The same draw is repeated for `block` consecutive days."""
    p=1/(1+eps); n=T//block; alive=np.zeros(n+2); alive[0]=1.; dead=0.; out={}
    for b in range(1,n+1):
        g=np.arange(b)                                         # good blocks among the first b-1
        S0=block*(g*eps-(b-1-g)); V0=block*(g*eps*eps+(b-1-g)); a=alive[:b]; new=np.zeros(n+2)
        for s,q in ((1,p),(0,1-p)):
            x=eps if s else -1.; h=np.zeros(b,bool)
            for d in range(1,block+1):
                S=S0+d*x; V=V0+d*x*x
                if post: h|=(np.max([l*S-pr*V for l,pr in ls],0)>=log20)
                else: h|=(S-2*(log20+P2*V)>=0)
            dead+=q*a[h].sum(); new[g[~h]+s]+=q*a[~h]
        alive=new
        if b*block in marks: out[b*block]=dead
    out[n*block]=dead; return out
fmt=lambda o:', '.join(f'{100*v:.2f} % by day {k}' for k,v in o.items())
print('1. as proved: fixed start, fixed bet, daily luck new every day')
print('   gains +1/-1 like a fair coin              ',fmt(coin(4000,1.,1,(365,))))
for e in (.2,.05,.02): print(f'   gains +{e} almost always, -1 rarely (mean 0)',fmt(coin(int(120/e),e,1,(int(6/e)+1,))))
print('2. "true advantage" read as "expected when the forecast was ISSUED"; luck of a spell lasts `lead` days')
for b in (2,3):
    print(f'   lead {b}: fair coin                          ',fmt(coin(3000,1.,b,(12,365-365%b))))
    for e in (.2,.05,.02): print(f'   lead {b}: +{e} almost always, -1 rarely       ',fmt(coin(int(60/e)//b*b,e,b,())))
ls=[(l,-math.log(1-l)-l) for l in np.concatenate([np.geomspace(.004,.1,40),np.linspace(.11,.99,89)])]
print('3. size of the bet chosen after seeing the data (best l of the day)')
print('   fair coin                                 ',fmt(coin(6000,1.,1,(100,365,1000,3000),math.log(20),True,ls)))
for e in (.2,.05): print(f'   +{e} almost always, -1 rarely              ',fmt(coin(int(60/e),e,1,(),math.log(20),True,ls)))
