"""Error scale s[city,hour,lead] for every test block: out-of-fold inside the training range, final model afterwards (mean of 3 seeds). Feeds the whole-day and change studies."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/i1')
from comum import *
F=base('v3_visto'); X=np.load(f'{DIR}/X_v3.npy'); obs=np.load(f'{A.R}/explora/obs.npy')[...,0]; r=obs[...,None]-F; nc,n,nl,nk=X.shape; h=np.arange(n); fino=ralo(n); Z=X.reshape(-1,nk); y=np.abs(r).reshape(-1); H=np.broadcast_to(h[None,:,None],(nc,n,nl)).reshape(-1); f3=np.broadcast_to(fino[None,:,None],(nc,n,nl)).reshape(-1)
for a,b in BL:
    tr=a-A.EMBARGO; S=np.zeros((nc,n,nl),np.float32); v=np.isfinite(y)&f3&(H>=H0)&(H<tr)
    for sd in(1,2,3):
        P=np.full(nc*n*nl,np.nan,np.float32)
        with A.vaga():
            for i,j,g in dobras(H0,tr): m=ajusta(Z,y,v&((H<i-g)|(H>=j+g)),{},sd); s=(H>=i)&(H<j); P[s]=m.predict(Z[s],num_threads=NAC['num_threads'])
            m=ajusta(Z,y,v,{},sd); s=(H>=tr)&(H<b); P[s]=m.predict(Z[s],num_threads=NAC['num_threads'])
        S+=np.maximum(P.reshape(nc,n,nl),.15)/3
    np.save(f'{DIR}/sfull_{a}.npy',S); print('escala',a,'ok',flush=True)
