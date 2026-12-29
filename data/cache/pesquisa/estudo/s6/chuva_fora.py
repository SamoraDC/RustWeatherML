"""H-R3: chance of rain at cities never seen. Cf = other cities only | Mf = other cities + gauge pool with truth flag; both followed by the online recalibration of chuva.py"""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,piscina as Q,numpy as np,lightgbm as lgb,time,re
src=open('s6/chuva.py').read(); sem=int(sys.argv[1]); t=time.time(); exec(src[src.index("Pz=np.load"):src.index("P={a:np.full")])  # same data, parameters and recalibration as chuva.py
J=Q.info(); ixp=Pz['ix']; cB=np.broadcast_to(np.arange(nc)[:,None,None],(nc,n,nl)); P={a:np.full((nc,n,nl),np.nan) for a in('Cf','Mf')}; fl=lambda x,v:np.concatenate([x,np.full((len(x),1),v,np.float32)],1)
for a,b in [(a//6,b//6) for a,b in A.blocos(meses=4)]:
    for g,fora in Q.FORA:
        lim=a*6-A.EMBARGO; mc=np.isfinite(Y)&(hB<lim)&(hB>=28*24)&~np.isin(cB,sorted(fora)); mp=np.isfinite(yp)&(hP<lim)&(hP>=14*24)&Q.longe(sorted(fora),J)[ixp][:,None]; T=X[g,a:b].reshape(-1,k); na,nb=mp.sum(),mc.sum()
        P['Cf'][g,a:b]=treina(X[mc],Y[mc],arv=200).predict(T).reshape(len(g),b-a,nl); q=treina(np.concatenate([fl(XP[mp],0),fl(X[mc],1)]),np.concatenate([yp[mp],Y[mc]]),peso=np.concatenate([np.full(na,.5*(na+nb)/na),np.full(nb,.5*(na+nb)/nb)])); P['Mf'][g,a:b]=q.predict(fl(T,1)).reshape(len(g),b-a,nl)
    print(sem,(a,b),f'{time.time()-t:.0f}s',flush=True)
for a in('Cf','Mf'): P[a+'r']=recal(P[a])
np.savez(f's6/f_s{sem}.npz',**{a:v.astype(np.float32) for a,v in P.items()}); print(sem,'fim',f'{time.time()-t:.0f}s')
