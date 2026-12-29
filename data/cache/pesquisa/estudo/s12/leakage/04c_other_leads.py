"""Leakage lens, 4c: (i) inputs of lead l when every OTHER lead of every forecast field is destroyed (inputs only: the forecast is a deterministic function of them); (ii) training cut-offs measured on arrays that hold the hour index and go through the reshape of lead_ma.py."""
from common import *; import time; t0=time.time(); rng=np.random.default_rng(5); real=A.carrega
def broken(l):
    def f(nome,chaves=None):
        D_=real(nome,chaves)
        for k,x in D_.items():
            if x.ndim==4 and k!='obs':
                x=x.copy()
                for q in range(x.shape[2]):
                    if q!=l: x[:,:,q]=rng.normal(50,30,x[:,:,q].shape)
                D_[k]=x
        return D_
    return f
eq=lambda a,b:(a==b)|(np.isnan(a)&np.isnan(b)); C=np.load('s5/cid_cru_temp.npz'); X0=C['X']; B0=C['an']
for l in range(3):
    A.carrega=broken(l); Z,O=M2.cidades(l); A.carrega=real; X,n,m,esc,y=crua.atributos_crus('temp',Z,A.LAT,A.LON,O,24*(l+1)); print(f'lead {l+1}: all other leads destroyed -> {int((~eq(X,X0[:,:,l])).sum())} of {X.size} inputs changed, base changed {int((~eq(m,B0[:,:,l])).sum())}',f'{time.time()-t0:.0f}s',flush=True)
T=X0.shape[1]; nd=T//24; h=np.arange(T); H_=np.broadcast_to(h[None,:],(14,T)); Hc=np.stack([H_[:,p::3] for p in range(3)],1).reshape(14,3,nd,8); assert all((Hc[0,p,d,q]==24*d+3*q+p) for p in range(3) for d in(0,5,700) for q in range(8))
for a,b in A.blocos(meses=4): L_=(a-A.EMBARGO)//24; print(f'block {a}..{b-1}: city rows in training end at hour {Hc[:,:,:L_].max()}, pool rows at hour {24*L_-1}; empty gap before the block {a-1-Hc[:,:,:L_].max()} h')
print('v3 (base/gera.py):',[(a,b,f'trained up to hour {a-A.EMBARGO-1}') for a,b in A.blocos((2024,8,1),(2026,2,1),2) if a>=8784])
