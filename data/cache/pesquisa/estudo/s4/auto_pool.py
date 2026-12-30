"""H-A9 on held-out pool stations (5 folds), 0-6 h series, Feb 2025..Jan 2026: members minus their own trailing 30-day same-hour deviation."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,piscina as Q,kalman as K,numpy as np,time
k=int(sys.argv[1]); t=time.time(); J=Q.info(); U=np.flatnonzero(J['usa']); rng=np.random.default_rng(20261225); fold=np.full(len(J['usa']),-1); fold[U]=rng.permutation(len(U))%5; a=A.hora(2025,2,1); lim=a-A.EMBARGO
f=f's4/auto_k{k}.npz'
if sys.argv[2]=='somas':  # equations of the stations of fold k
    R=[]
    for b in np.array_split(np.flatnonzero(fold==k),4): X,e,_=K.regressores(Q.mini('explora_pool',b),J['lat'][b],J['lon'][b],True); R.append(K.somas(X[:,:lim,0],e[:,:lim,0])[:4])
    np.savez(f,**{n:np.concatenate([r[i] for r in R]) for i,n in enumerate('Mcqn')}); print(k,'somas',f'{time.time()-t:.0f}s')
else:
    F=[dict(np.load(f's4/auto_k{j}.npz')) for j in range(5) if j!=k]; g=lambda n:np.concatenate([x[n] for x in F]).reshape(-1,*F[0][n].shape[2:]); pr=K.eb(*(g(n) for n in 'Mcqn')); ix=np.flatnonzero(fold==k); O=[]
    for b in np.array_split(ix,4): X,e,_=K.regressores(Q.mini('explora_pool',b),J['lat'][b],J['lon'][b],True); O.append(np.abs(e[:,:,0]-K.filtra(X[:,:,0],e[:,:,0],pr,24,270.)[0])[:,a:].astype(np.float16))
    r=np.load(f's4/tres_f{k}.npz'); assert np.array_equal(r['ix'],ix); np.savez_compressed(f's4/auto_r{k}.npz',ix=ix,auto=np.concatenate(O),um270=r['um270']); print(k,f'{time.time()-t:.0f}s')
