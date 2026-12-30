"""H-R2: does the gauge pool improve the chance of rain (6-h windows) at the 14 cities, fixed leads 1-3? Test Feb 2025..Jan 2026, 4-month blocks, training before each block minus 7 days.
C = cities only | P = pool only, recalibrated online per city (logistic, shrunk) | CP = cities with the pool logit as starting score | M = both, equal weight, with a truth-type flag | ref = share of wet models recalibrated the same way"""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,numpy as np,lightgbm as lgb,time
sem=int(sys.argv[1]); t=time.time(); Pz=np.load('s6/pool.npz'); Cz=np.load('s6/cid.npz'); XP,yp=Pz['X'],Pz['y']; X,y=Cz['X'],Cz['y']; N=list(Cz['nomes']); nc,n,nl,k=X.shape; w=np.arange(n)*6; hB=np.broadcast_to(w[None,:,None],(nc,n,nl)); hP=np.broadcast_to(w[None],yp.shape); Y=np.broadcast_to(y[...,None],(nc,n,nl)); par=dict(A.GBDT,objective='binary',learning_rate=.04,num_leaves=31,min_data_in_leaf=200,seed=sem,num_threads=6); lg=lambda p:np.log(np.clip(p,1e-3,1-1e-3)/(1-np.clip(p,1e-3,1-1e-3)))
def treina(x,yy,ini=None,peso=None,arv=300,**e):
    with A.vaga(): return lgb.train({**par,**e},lgb.Dataset(x,yy,init_score=ini,weight=peso),arv)
def recal(p,meia=120.):
    """online logistic recalibration per city and lead: a+b*logit(p), Newton step on decayed past sums, shrunk to (0,1)"""
    z=lg(p); o=np.full_like(p,np.nan)
    for l in range(nl):
        kk=4*(l+1); f=.5**(1/(4*meia)); th=np.tile([0.,1.],(nc,1)); H=np.tile(np.diag([30.,30.]),(nc,1,1)); H0=H.copy()
        for i in range(n):
            if i>=kk:
                j=i-kk; ok=np.isfinite(y[:,j])&np.isfinite(z[:,j,l])
                H=f*H+(1-f)*H0
                for c in np.flatnonzero(ok): x=np.array([1.,z[c,j,l]]); q=1/(1+np.exp(-x@th[c])); H[c]+=q*(1-q)*np.outer(x,x); th[c]+=np.linalg.solve(H[c],x*(y[c,j]-q))
            o[:,i,l]=1/(1+np.exp(-(th[:,0]+th[:,1]*z[:,i,l])))
    return o
P={a:np.full((nc,n,nl),np.nan) for a in('C','P0','CP','M')}; B=[(a//6,b//6) for a,b in A.blocos(meses=4)]
for a,b in B:
    lim=a*6-A.EMBARGO; mp=np.isfinite(yp)&(hP<lim)&(hP>=14*24); mc=np.isfinite(Y)&(hB<lim)&(hB>=28*24); T=X[:,a:b].reshape(-1,k); f=treina(XP[mp],yp[mp]); g=treina(X[mc],Y[mc],arv=200); P['C'][:,a:b]=g.predict(T).reshape(nc,b-a,nl); zt=f.predict(T,raw_score=True); P['P0'][:,a:b]=1/(1+np.exp(-zt)).reshape(nc,b-a,nl); h=treina(X[mc],Y[mc],ini=f.predict(X[mc],raw_score=True),arv=150,learning_rate=.03); P['CP'][:,a:b]=1/(1+np.exp(-(zt+h.predict(T,raw_score=True)))).reshape(nc,b-a,nl)
    na,nb=mp.sum(),mc.sum(); fl=lambda x,v:np.concatenate([x,np.full((len(x),1),v,np.float32)],1); q=treina(np.concatenate([fl(XP[mp],0),fl(X[mc],1)]),np.concatenate([yp[mp],Y[mc]]),peso=np.concatenate([np.full(na,.5*(na+nb)/na),np.full(nb,.5*(na+nb)/nb)])); P['M'][:,a:b]=q.predict(fl(T,1)).reshape(nc,b-a,nl); print(sem,(a,b),na,nb,f'{time.time()-t:.0f}s',flush=True)
P['P']=recal(P['P0']); P['ref']=recal(np.clip(X[...,N.index('frac')],.02,.98)); np.savez(f's6/r_s{sem}.npz',**{a:v.astype(np.float32) for a,v in P.items()}); print(sem,'fim',f'{time.time()-t:.0f}s')
