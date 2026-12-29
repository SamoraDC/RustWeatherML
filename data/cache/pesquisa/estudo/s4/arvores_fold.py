"""H-A12 / H-L3: trees on the filter at held-out regions of the pool. One training set (before Feb 2025 minus 7 days) per fold."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,piscina as Q,numpy as np,time,json
sem=int(sys.argv[1]); obj=sys.argv[2]; t=time.time(); J=Q.info(); d=f'{A.R}/linhas_pool/explora_pool_k_p3/'; X=np.load(d+'X.npy',mmap_mode='r'); y,s,h=(np.load(d+k+'.npy') for k in('y','s','h')); cel=np.floor((J['lat']+90)/8).astype(int)*100+np.floor((J['lon']+180)/8).astype(int); u,inv=np.unique(cel,return_inverse=True); fc=np.random.default_rng(20261225).permutation(len(u))%5; fold=fc[inv]; a=A.hora(2025,2,1); lim=a-A.EMBARGO; te=h>=a; P=np.full(len(y),np.nan,np.float32)
for k in range(5):
    fora=fold==k; la,lo=np.radians(J['lat']),np.radians(J['lon']); perto=np.zeros(len(fora),bool)
    for i in np.flatnonzero(fora&J['usa']): perto|=Q.km(J['lat'][i],J['lon'][i],J['lat'],J['lon'])<150
    tr=np.flatnonzero((h<lim)&~(fora|perto)[s]); f=Q.treina_mista(np.asarray(X[tr]),y[tr],par=dict(seed=sem,objective=obj)); i=np.flatnonzero(te&fora[s]); P[i]=f.predict(np.asarray(X[i]),num_threads=8); print(obj,sem,k,'estacoes fora',int((fora&J['usa']).sum()),'treino',len(tr),f"filtro {np.abs(y[i]).mean():.4f} arvores {np.abs(y[i]-P[i]).mean():.4f}",f'{time.time()-t:.0f}s',flush=True)
np.save(f's4/fold_{obj}_s{sem}.npy',P[te]); np.savez('s4/fold_ref.npz',y=y[te],s=s[te],h=h[te],fold=fold)
