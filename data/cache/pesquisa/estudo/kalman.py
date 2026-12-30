"""Hierarchical linear filter: every station has coefficients b_s = b0 + d_s, d_s ~ N(0,S0) learned from many stations (empirical Bayes), updated online (Kalman) and relaxing back to the prior.
Error model: e_h = x_h'(b0+d_h) + n_h, n AR(1) with parameter phi and variance R (own running estimate per station). Forecast of hour h at lead L uses only what was observed up to h-L."""
import numpy as np,numba as nb,warnings; import arnes as A
NOMES=['um','c1','s1','c2','s2','nuvem','nuvem_c1','nuvem_s1','u','v','u_c1','u_s1','v_c1','v_s1','anom','seco','seco_c1','seco_s1','vento','vento_c1','vento_s1','dt3']+['d_'+m for m in A.M7]
PASSO={0:3,3:3,4:6,5:1,6:6}  # native output step (h) of ifs025, gem, jma, arpege, aifs; gfs and icon are hourly
def refaz_grossos(T,T2=None):
    """T[station,hour,lead,model]: members with 3/6-hourly output become R + linear interpolation of (member - R) between native steps, R = mean of the hourly models.
    T2 (audit H-D1): same array one lead older; the right-hand native step is then taken from it (no value from a run younger than the rule)."""
    with warnings.catch_warnings(): warnings.simplefilter('ignore'); R=np.nanmean(T[...,[1,2,5]],-1)
    Y=T.copy(); n=T.shape[1]; h=np.arange(n)
    for m,p in PASSO.items():
        if p==1: continue
        a=h-h%p; b=np.minimum(a+p,n-1); x=((h%p)/p)[None,:,None]; B=T if T2 is None else T2; Da=T[...,m][:,a]-R[:,a]; Db=B[...,m][:,b]-R[:,b]; z=R+(1-x)*Da+x*Db; Y[...,m]=np.where(h[None,:,None]%p==0,T[...,m],z)
    return Y
def regressores(D,lat,lon,auto=False):
    """x[station,hour,lead,p], e[station,hour,lead] = observation - mean of the models, mean"""
    T=D['T']; nc,n,nl,nm=T.shape; so,_=A.sol(n,lat,lon); w=2*np.pi/24; c1,s1,c2,s2=np.cos(so*w),np.sin(so*w),np.cos(2*so*w),np.sin(2*so*w)
    with warnings.catch_warnings(): warnings.simplefilter('ignore'); mu=np.nanmean(T,-1)
    X=np.zeros((nc,n,nl,len(NOMES)),np.float32); z=lambda a:np.where(np.isfinite(a),a,0.)
    for l in range(nl):
        q=D['I_cloud'][:,:,l,0]/100-.5; r=np.radians(D['I_wd'][:,:,l,0]); ws=D['I_ws'][:,:,l,0]; u,v=-ws*np.sin(r)/5,-ws*np.cos(r)/5; m=mu[:,:,l]; an=(m-A.media_nan([A.atras(m,24*j) for j in range(1,31)],3))/5; g=(T[:,:,l,2]-D['I_dew'][:,:,l,0]-8)/8; vs=(ws-3)/3; d3=(m-A.atras(m,3))/5
        L=[np.ones_like(m),c1,s1,c2,s2,q,q*c1,q*s1,u,v,u*c1,u*s1,v*c1,v*s1,np.clip(an,-3,3),np.clip(g,-1,4),np.clip(g,-1,4)*c1,np.clip(g,-1,4)*s1,np.clip(vs,-1,5),np.clip(vs,-1,5)*c1,np.clip(vs,-1,5)*s1,np.clip(d3,-3,3)]+[np.clip(T[:,:,l,k]-m-(A.media_nan([A.atras(T[:,:,l,k]-m,24*j) for j in range(1,31)],5) if auto else 0.),-6,6) for k in range(nm)]
        for i,a in enumerate(L): X[:,:,l,i]=z(a)
    return X,(D['obs'][...,0][...,None]-mu).astype(np.float32),mu.astype(np.float32)
@nb.njit(parallel=True,cache=True)
def _somas(X,e,phi,ini,fim):
    """whitened normal equations per unit u: hours ini[u]..fim[u] of station est[u] (here one unit per row of ini)"""
    S,H,p=X.shape; U=ini.shape[1]; M=np.zeros((S,U,p,p)); c=np.zeros((S,U,p)); q=np.zeros((S,U)); n=np.zeros((S,U)); f=np.sqrt(1-phi*phi)
    for s in nb.prange(S):
        g=np.zeros(p)
        for u in range(U):
            for h in range(max(1,ini[s,u]),fim[s,u]):
                if not np.isfinite(e[s,h]): continue
                if np.isfinite(e[s,h-1]):
                    for i in range(p): g[i]=X[s,h,i]-phi*X[s,h-1,i]
                    z=e[s,h]-phi*e[s,h-1]
                else:
                    for i in range(p): g[i]=X[s,h,i]*f
                    z=e[s,h]*f
                for i in range(p):
                    c[s,u,i]+=g[i]*z
                    for j in range(i+1): M[s,u,i,j]+=g[i]*g[j]
                q[s,u]+=z*z; n[s,u]+=1
            for i in range(p):
                for j in range(i): M[s,u,j,i]=M[s,u,i,j]
    return M,c,q,n
def somas(X,e,phi=.74,unidade=24*91):
    """whitened normal equations of every station-quarter: everything the prior needs, small enough to cache. X[station,hour,p]"""
    S,H,_=X.shape; a=np.arange(0,H,unidade); ini=np.tile(a,(S,1)); fim=np.minimum(ini+unidade,H); return (*_somas(X.astype(np.float32),e.astype(np.float32),phi,ini,fim),fim[0])
def eb(M,c,q,n,phi=.74,minimo=800,voltas=60):
    """empirical Bayes from station-quarters [unit,...]: b0, S0 (between units), R0 (median noise variance)"""
    p=M.shape[-1]; k=n>=minimo; M,c,q,n=M[k],c[k],q[k],n[k]; r=np.linalg.solve(M+np.eye(p)*5.,c[...,None])[...,0]; s2=(q-2*(r*c).sum(1)+np.einsum('ui,uij,uj->u',r,M,r))/n; ok=s2>1e-3; M,c,s2=M[ok],c[ok],s2[ok]
    Aw=M/s2[:,None,None]; cw=c/s2[:,None]; SA=Aw.sum(0)+np.eye(p)*1e-3; b0=np.linalg.solve(SA,cw.sum(0)); S0=np.eye(p)*.25
    for _ in range(voltas):
        C=np.linalg.inv(Aw+np.linalg.inv(S0+np.eye(p)*1e-6)); d=np.einsum('uij,uj->ui',C,cw-Aw@b0); b0=np.linalg.solve(SA,(cw-np.einsum('uij,uj->ui',Aw,d)).sum(0)); S0=(np.einsum('ui,uj->ij',d,d)+C.sum(0))/len(d)
    return dict(b0=b0,S0=(S0+S0.T)/2,R0=float(np.median(s2)/(1-phi*phi)),phi=phi,unidades=int(len(d)))
def adapta(pr,M,c,q,n,kappa=10.,minimo=800):
    """third level: move the prior mean (not its covariance) to another lead time, using the few stations that have that lead; the old mean counts as `kappa` station-quarters"""
    k=n>=minimo; M,c,q,n=M[k],c[k],q[k],n[k]; p=M.shape[-1]; b0,S0,phi=pr['b0'],pr['S0'],pr['phi']; I=np.linalg.inv(S0+np.eye(p)*1e-6); r=np.linalg.solve(M+np.eye(p)*5.,c[...,None])[...,0]; s2=(q-2*(r*c).sum(1)+np.einsum('ui,uij,uj->u',r,M,r))/n; Aw=M/s2[:,None,None]; cw=c/s2[:,None]
    G=I[None]-I@np.linalg.inv(Aw+I)@I; h=np.einsum('ij,ujk,uk->ui',I,np.linalg.inv(Aw+I),cw); return dict(pr,b0=np.linalg.solve(G.sum(0)+kappa*I,h.sum(0)+kappa*I@b0),R0=float(np.median(s2)/(1-phi*phi)))
def prior(X,e,phi=.74,h1=None,unidade=24*91,minimo=800,voltas=60):
    """convenience: prior from X[station,hour,p] using hours < h1 only"""
    h1=h1 or X.shape[1]; M,c,q,n,_=somas(X[:,:h1],e[:,:h1],phi,unidade); f=lambda x:x.reshape(-1,*x.shape[2:]); return eb(f(M),f(c),f(q),f(n),phi,minimo,voltas)
@nb.njit(parallel=True,cache=True)
def _filtra(X,e,b0,S0,R0,phi,rd,L,inicio):
    """returns forecast correction, state sd and running noise variance at each hour, all from information up to hour-L"""
    S,H,p=X.shape; out=np.full((S,H),np.nan,np.float32); sd=np.full((S,H),np.nan,np.float32); rv=np.full((S,H),np.nan,np.float32); f2=1-phi*phi; lam=.5**(1/(24*30.)); rL=rd**(L/24.)
    for s in nb.prange(S):
        d=np.zeros(p); P=S0.copy(); R=R0; g=np.zeros(p); K=np.zeros(p); D=np.zeros((L,p)); V=np.zeros((L,p,p)); Q=np.zeros(L)
        for h in range(H):
            k=h%L  # slot written L hours ago
            if h>=L and h-L>=inicio[s]: dd=D[k]; PP=V[k]; rr=Q[k]
            else: dd=np.zeros(p); PP=S0; rr=R0
            y=0.; vv=0.
            for i in range(p):
                xi=X[s,h,i]; y+=xi*(b0[i]+rL*dd[i]); t=0.
                for j in range(p): t+=(rL*rL*PP[i,j]+(1-rL*rL)*S0[i,j])*X[s,h,j]
                vv+=xi*t
            out[s,h]=y; sd[s,h]=np.sqrt(max(vv,0.)); rv[s,h]=rr
            if h%24==0:  # once a day: relax to the prior
                for i in range(p):
                    d[i]*=rd
                    for j in range(p): P[i,j]=rd*rd*P[i,j]+(1-rd*rd)*S0[i,j]
            if h>=max(1,inicio[s]) and np.isfinite(e[s,h]):
                ant=h-1>=inicio[s] and np.isfinite(e[s,h-1]); r0=e[s,h]
                for i in range(p): r0-=X[s,h,i]*(b0[i]+d[i])
                if ant:
                    z=e[s,h]-phi*e[s,h-1]; N=f2*R
                    for i in range(p): g[i]=X[s,h,i]-phi*X[s,h-1,i]
                else:
                    z=e[s,h]; N=R
                    for i in range(p): g[i]=X[s,h,i]
                Sg=N
                for i in range(p):
                    t=0.
                    for j in range(p): t+=P[i,j]*g[j]
                    K[i]=t; Sg+=g[i]*t; z-=g[i]*(b0[i]+d[i])
                m=4*np.sqrt(Sg); z=min(max(z,-m),m)
                for i in range(p):
                    d[i]+=K[i]*z/Sg
                    for j in range(p): P[i,j]-=K[i]*K[j]/Sg
                R=lam*R+(1-lam)*min(r0*r0,25*R)
            D[k]=d; V[k]=P; Q[k]=R
    return out,sd,rv
def filtra(X,e,pr,L,meia=90.,inicio=None):
    """X[station,hour,p], e[station,hour]; L = hours between the last usable observation and the target hour. inicio: first hour with observations of each station (new station)"""
    return _filtra(X.astype(np.float32),e.astype(np.float32),pr['b0'],pr['S0'],pr['R0'],pr['phi'],.5**(1/meia),int(L),np.zeros(X.shape[0],np.int64) if inicio is None else np.asarray(inicio,np.int64))
