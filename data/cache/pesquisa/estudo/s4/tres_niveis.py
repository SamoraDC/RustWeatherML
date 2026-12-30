"""H-A11 on held-out POOL stations (5 folds), 0-6 h series, scored Feb 2025..Jan 2026; priors from the other stations before Feb 2025.
um = one scale, 90 d (tuned before) | um270 | tres = world + station (730 d) + season (45 d), covariances by EM | so_est = station part only (Sd=0), to see where a gain comes from"""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,piscina as Q,piscina2 as Q2,kalman as K,kalman2 as K2,numpy as np,time
k=int(sys.argv[1]); t=time.time(); S=Q2.somas_pool(); J=Q.info(); U=np.flatnonzero(J['usa']); rng=np.random.default_rng(20261225); fold=np.full(len(J['usa']),-1); fold[U]=rng.permutation(len(U))%5; a=A.hora(2025,2,1); lim=a-A.EMBARGO
tr=(fold>=0)&(fold!=k); q=S['fim']<=lim; g=lambda x:x[tr][:,q].reshape(-1,*x.shape[2:]); est=np.repeat(np.flatnonzero(tr),int(q.sum())); p1=Q2.prior_pool(S,tr,lim); p3=K2.eb2(g(S['M']),g(S['c']),g(S['q']),g(S['n']),est); print(k,'EM',f'{time.time()-t:.0f}s','estacoes',p3['estacoes'],'unidades',p3['unidades'],'R0',round(p1['R0'],2),round(p3['R0'],2),'tracos: S0',np.trace(p1['S0']).round(2),'Sa',np.trace(p3['Sa']).round(2),'Sd',np.trace(p3['Sd']).round(2),flush=True)
ix=np.flatnonzero(fold==k); out={n:[] for n in('um','um270','tres','cru')}; sd=[]
for b in np.array_split(ix,3):
    X,e,_=K.regressores(Q.mini('explora_pool',b),J['lat'][b],J['lon'][b]); X,e=X[:,:,0],e[:,:,0]; o,s,v=K2.filtra(X,e,p3,24); s1=None
    for n,z in(('um',K.filtra(X,e,p1,24,90.)[0]),('um270',K.filtra(X,e,p1,24,270.)[0]),('tres',o),('cru',np.zeros_like(o))): out[n].append(np.abs(e-z)[:,a:].astype(np.float16))
    r=(e-o)[:,a:]/np.sqrt(s**2+v)[:,a:]; sd.append(np.nanmean(r**2,1)); print(k,len(b),f'{time.time()-t:.0f}s',flush=True)
np.savez_compressed(f's4/tres_f{k}.npz',ix=ix,z2=np.concatenate(sd),**{n:np.concatenate(v) for n,v in out.items()})
