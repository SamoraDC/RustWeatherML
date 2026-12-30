"""Allowed tuning of H-A8: half-life of the relaxation in {30, 90, 270} days. Pool only, 0-6 h series: prior from 4/5 of the stations with data before 2024-11-01, score on the other 1/5 in 2024-11..2025-01. No city, no test period."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,piscina as Q,piscina2 as Q2,kalman as K,numpy as np,time
t=time.time(); S=Q2.somas_pool(); J=Q.info(); U=np.flatnonzero(J['usa']); rng=np.random.default_rng(20261225); fold=np.full(len(J['usa']),-1); fold[U]=rng.permutation(len(U))%5; print('somas',f'{time.time()-t:.0f}s','estacoes',len(U),flush=True)
a,b=A.hora(2024,11,1),A.hora(2025,2,1); R={m:[] for m in(30.,90.,270.,1e6)}; cru=[]; red=[]
for k in range(5):
    ix=np.flatnonzero(fold==k)[:60]; pr=Q2.prior_pool(S,(fold>=0)&(fold!=k),a); X,e,mu=K.regressores({c:v[:,:b] for c,v in Q.mini('explora_pool',ix).items()},J['lat'][ix],J['lon'][ix]); cru.append(np.nanmean(np.abs(e[:,a:b,0]),1)); red.append(J['rede'][ix])
    for m in R: R[m].append(np.nanmean(np.abs(e[:,:,0]-K.filtra(X[:,:,0],e[:,:,0],pr,24,m)[0])[:,a:b],1))
    print(k,'unidades',pr['unidades'],f'{time.time()-t:.0f}s',flush=True)
cru,red=np.concatenate(cru),np.concatenate(red); print('cru',np.nanmean(cru).round(4)); q={m:np.concatenate(v) for m,v in R.items()}
for m,v in q.items(): print(f'meia-vida {m:>9.0f} d: MAE {np.nanmean(v):.4f} | INMET {np.nanmean(v[red=="inmet"]):.4f} | aeroportos {np.nanmean(v[red!="inmet"]):.4f} | contra 270 d: {100*np.nanmean(1-v/q[270.]):+.2f}%')
A.registra('s4_meia_vida',tipo='H-A8 ajuste permitido',**{str(int(m)):float(np.nanmean(v)) for m,v in q.items()},cru=float(np.nanmean(cru)),estacoes=len(cru))
