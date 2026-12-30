"""Trees of any variable trained on the pool only (0-6 h rows, stations > 150 km from every one of the 14 cities), applied at leads 1-3 to the 14 cities. 4-month blocks, Feb 2025..Jan 2026."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,piscina as Q,motor as M,motor2 as M2,numpy as np,time
var,sem=sys.argv[1],int(sys.argv[2]); t=time.time(); J=Q.info(); lim0=A.hora(2025,2,1)-A.EMBARGO; S=M.somas(var); fcid=f's5/cid_{var}.npz'
if not os.path.exists(fcid):
    X=an=esc=None; O=None
    PR={tuple(g):M.prior(S,J['usa']&Q.longe(f,J),lim0) for g,f in Q.FORA}
    for l in range(3):
        Z,O=M2.cidades(l)
        for g,_ in Q.FORA:
            x,N,a_,e_,sd,rv=M2.atributos(var,{k:v[g] for k,v in Z.items()},A.LAT[g],A.LON[g],O[g],PR[tuple(g)],24*(l+1),l+1.)
            if X is None: X=np.full((14,x.shape[1],3,x.shape[2]),np.nan,np.float32); an=np.full((14,x.shape[1],3),np.nan,np.float32); esc=an.copy(); dp=an.copy()
            X[g,:,l]=x; an[g,:,l]=a_; esc[g,:,l]=e_; dp[g,:,l]=np.sqrt(sd**2+rv)
    np.savez(fcid,X=X,an=an,esc=esc,dp=dp,y=M2.alvo(var,O),nomes=np.array(N))
C=np.load(fcid); X,an,esc,y=C['X'],C['an'],C['esc'],C['y']; R,N=M2.linhas(var); assert N==list(C['nomes']); k=len(N); P=np.full(an.shape,np.nan,np.float32); lo=Q.longe(list(range(14)),J)
for a,b in A.blocos(meses=4):
    i=np.flatnonzero((R['h']<a-A.EMBARGO)&lo[R['s']]); f=Q.treina_mista(np.asarray(R['X'][i]),R['y'][i],par=dict(seed=sem)); P[:,a:b]=f.predict(X[:,a:b].reshape(-1,k),num_threads=8).reshape(14,b-a,3); print(var,sem,(a,b),len(i),f'{time.time()-t:.0f}s',flush=True)
Y=an+esc*P; Y=np.maximum(Y,0) if var in('ws','gust') else Y; np.save(f's5/arv_{var}_s{sem}.npy',Y.astype(np.float32)); q=lambda z:np.nanmean(np.where(np.isfinite(P),np.abs(y[...,None]-z),np.nan),(0,1)).round(4); print(var,sem,'filtro',q(an),'arvores',q(Y),f'{time.time()-t:.0f}s')
