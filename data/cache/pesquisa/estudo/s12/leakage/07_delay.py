"""Leakage lens, 7: memory delay sweep with the saved RAW networks at held-out regions (inference only). delay = how many days old the newest day in the memory is (the study uses 2).
Positive control: delay 0 puts the answer in the memory and delay 1 uses yesterday (not known 24 h ahead for the later hours): they must look much better. A hidden leak at delay 2 would show as a cliff between 2 and 3."""
from common import *; import time; t0=time.time(); F,cel=D.folds(U); var='cru_temp'; d=dtab(var); s,h,y=(np.load(d+k+'.npy') for k in('s','h','y')); X=np.load(d+'X.npy',mmap_mode='r'); me,dp,ey,N,ix=scale(var); E={}; C=[]; L=(0,1,2,3,4,7,14,30,60,10**4)
for k in range(5):
    g=F[k][1][1::4]; i=np.flatnonzero(np.isin(s,U[g])); Zr,Y,Mk=ma.denso(np.asarray(X[i])[:,ix],y[i],s[i],h[i],U[g],len(ix)); Zn=norm(Zr,me,dp)*Mk[...,None]; m=net(f's8/m_cru_temp_longo_s1_k{k}.pt')[0]; C.append(cel[g])
    for q in L: p=run(m,Zn,Y/ey,Mk,atraso=q)[0]*ey; E.setdefault(q,[]).append(np.where(Mk[:,a2:]>0,np.abs(Y-p)[:,a2:],np.nan))
    print(k,len(g),f'{time.time()-t0:.0f}s',flush=True)
C=np.concatenate(C); E={q:np.concatenate(v) for q,v in E.items()}; W=E[2].shape[1]//7
for q in L: ok=np.isfinite(E[2]); w=lambda x:np.where(ok,x,0.)[:,:W*7].reshape(len(x),W,-1).sum(2); r=A.ganho_pool(w(E[2]),w(E[q]),C); print(f"delay {q if q<10**4 else 'never (no memory)'}: MAE {E[q][ok].mean():.4f} | against delay 2: {r['ganho']:+.2f}% {r['ic']}")
