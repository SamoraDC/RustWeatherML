"""Paired comparison of saved year-2 forecasts on the pool (two-way clustered interval). usage: compara_ma.py var A B   with A,B in: filtro | arv:1,2,3 | <label>:1,2,3 (seeds averaged) | a+b (half-half blend)"""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')); import arnes as A,numpy as np,glob
def base(var):
    f=sorted(glob.glob(f's8/p_{var}_*.npz'))[0]; z=np.load(f); return z['Y'],z['M'],z['cel'],float(z['ey'])
def le(var,r,ey):
    if '+' in r: return np.mean([le(var,x,ey) for x in r.split('+')],0)
    if r=='filtro': return 0.
    n,s=r.split(':'); return np.mean([np.load(f's8/{n}_{var}_s{q}.npy') if n in('arv','arvl1') else np.load(f's8/p_{var}_{n}_s{q}.npz')['P'][...,0]*ey for q in s.split(',')],0)
def perdas(var,r,q=None):
    Y,M,cel,ey=base(var); p=le(var,r,ey); e=np.abs(Y-p); return e,M,cel
def compara(var,a,b):
    ea,M,cel=perdas(var,a); eb,_,_=perdas(var,b); ok=M&np.isfinite(ea)&np.isfinite(eb); W=ok.shape[1]//7; f=lambda e:np.where(ok,e,0.)[:,:W*7].reshape(len(e),W,-1).sum(2); n=ok[:,:W*7].reshape(len(ok),W,-1).sum(2); r=A.ganho_pool(f(ea),f(eb),cel); r['mae_a'],r['mae_b']=[round(float((f(e).sum(1)/n.sum(1))[n.sum(1)>0].mean()),4) for e in(ea,eb)]; return r
if __name__=='__main__':
    v=sys.argv[1]; ps=sys.argv[2:]
    for i in range(0,len(ps),2): r=compara(v,ps[i],ps[i+1]); print(f"{v}: {ps[i]} -> {ps[i+1]}: MAE {r['mae_a']} -> {r['mae_b']}  gain {r['ganho']:+.2f}% {r['ic']} p={r['p']:.4f} better at {100*r['melhoram']:.0f}% of {r['estacoes']} stations, {r['celulas']} cells"); A.registra(f's8_{v}_{ps[i]}_x_{ps[i+1]}',**r)
