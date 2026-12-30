"""H-C1, mean part: a model trained directly on the temperature change against the difference of two corrected forecasts (v3_visto).
k=1,3,6: y(h)-y(h-k) at the same lead. k=24: y(h)-y(h-24), partner = previous day of the same issue (lead l-1), or the known observation for lead 1.
Direct model = production features at hour h + change of the raw mean, of each model around it and of cloud, radiation, wind, dew-point gap and pressure over k hours; target = observed change - change of the raw mean; same trees, same blocks, same thinning as the base; 3 seeds."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/i1')
from comum import *; import time
D=A.carrega(chaves=['T','obs','I_dew','I_cloud','I_ws','I_wd','I_gust','I_pres','I_rad','G_cape','G_cloud']); X,N,mu=A.tabela_v3(D); o=D['obs'][...,0]; T=D['T']; nc,n,nl,nm=T.shape; t0=time.time()
def par(x,k,l):
    """partner value k hours earlier: same lead for k<24, lead l-1 for k=24 (NaN where the partner is an observation)"""
    return A.atras(x[:,:,l],k) if k<24 else (A.atras(x[:,:,l-1],24) if l else np.full(x[:,:,0].shape,np.nan,np.float32))
fis=np.stack([D['I_cloud'][...,0],D['I_rad'][...,0],D['I_ws'][...,0],T[...,2]-D['I_dew'][...,0],D['I_pres'][...,0]],-1); del D
for k in [int(x) for x in sys.argv[1].split(',')]:
    E=[]; dm=[]
    for l in range(nl):
        pm=par(mu,k,l) if not(k==24 and l==0) else A.atras(o,24); d=mu[:,:,l]-pm; dm.append(d); f=[d]
        for m in range(nm): p=par(T[...,m],k,l) if not(k==24 and l==0) else A.atras(T[:,:,0,m],24); f.append(T[:,:,l,m]-p-(mu[:,:,l]-(pm if not(k==24 and l==0) else A.atras(mu[:,:,0],24))))
        for j in range(5): p=par(fis[...,j],k,l) if not(k==24 and l==0) else A.atras(fis[:,:,0,j],24); f.append(fis[:,:,l,j]-p)
        E.append(np.stack(f,-1).astype(np.float32))
    XX=np.concatenate([X,np.stack(E,2)],-1).astype(np.float32); dm=np.stack(dm,2); al=(o-A.atras(o,k))[...,None]-dm; P=np.zeros(al.shape,np.float32)
    for sd in(1,2,3): P+=(A.caminhada(XX,al,BL,par=dict(seed=sd),passo=2)+dm)/3; np.save(f'{DIR}/dir_{k}.npy',P*(3/sd)); print('direto',k,sd,f'{time.time()-t0:.0f}s',flush=True)
    del XX
print('fim',flush=True)
