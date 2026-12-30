"""Three-level filter: b = b0 (world) + a_s (station, slow) + d_s (season, fast). Same error model and issue-time rule as kalman.py."""
import numpy as np,numba as nb; import kalman as K
def eb2(M,c,q,n,est,phi=.74,minimo=800,voltas=80):
    """EM for nested random effects. M[unit,p,p], c, q, n: whitened equations per station-quarter; est[unit] = station id. Returns b0, Sa, Sd, R0"""
    p=M.shape[-1]; k=n>=minimo; M,c,q,n,est=M[k],c[k],q[k],n[k],np.asarray(est)[k]; r=np.linalg.solve(M+np.eye(p)*5.,c[...,None])[...,0]; s2=(q-2*(r*c).sum(1)+np.einsum('ui,uij,uj->u',r,M,r))/n; ok=s2>1e-3; M,c,s2,est=M[ok],c[ok],s2[ok],est[ok]; _,e=np.unique(est,return_inverse=True); ne=e.max()+1
    Aw=M/s2[:,None,None]; cw=c/s2[:,None]; b0=np.linalg.solve(Aw.sum(0)+np.eye(p)*1e-3,cw.sum(0)); Sa=np.eye(p)*.15; Sd=np.eye(p)*.1; I=np.eye(p)*1e-6
    for _ in range(voltas):
        Id=np.linalg.inv(Sd+I); C=np.linalg.inv(Aw+Id); G=Id[None]-Id@C@Id; h=np.einsum('ij,ujk,uk->ui',Id,C,cw); GS=np.zeros((ne,p,p)); hs=np.zeros((ne,p)); np.add.at(GS,e,G); np.add.at(hs,e,h-G@b0)
        V=np.linalg.inv(GS+np.linalg.inv(Sa+I)); m=np.einsum('sij,sj->si',V,hs); md=np.einsum('uij,uj->ui',C,cw-np.einsum('uij,uj->ui',Aw,b0+m[e])); CA=C@Aw; vd=C+CA@V[e]@np.transpose(CA,(0,2,1))
        Sa=(np.einsum('si,sj->ij',m,m)+V.sum(0))/ne; Sd=(np.einsum('ui,uj->ij',md,md)+vd.sum(0))/len(e); b0=np.linalg.solve(G.sum(0)+np.eye(p)*1e-3,(h-np.einsum('uij,uj->ui',G,m[e])).sum(0))
    return dict(b0=b0,Sa=(Sa+Sa.T)/2,Sd=(Sd+Sd.T)/2,R0=float(np.median(s2)/(1-phi*phi)),phi=phi,estacoes=int(ne),unidades=len(e))
@nb.njit(parallel=True,cache=True)
def _f2(X,e,b0,Sa,Sd,R0,phi,ra,rd,L,inicio):
    S,H,p=X.shape; out=np.full((S,H),np.nan,np.float32); sd=np.full((S,H),np.nan,np.float32); rv=np.full((S,H),np.nan,np.float32); f2=1-phi*phi; lam=.5**(1/(24*30.)); la=ra**(L/24.); ld=rd**(L/24.)
    for s in nb.prange(S):
        a=np.zeros(p); d=np.zeros(p); A=Sa.copy(); B=np.zeros((p,p)); D=Sd.copy(); R=R0; g=np.zeros(p); Ka=np.zeros(p); Kd=np.zeros(p); Fa=np.zeros((L,p)); Fd=np.zeros((L,p)); FA=np.zeros((L,p,p)); FB=np.zeros((L,p,p)); FD=np.zeros((L,p,p)); Q=np.zeros(L)
        for h in range(H):
            k=h%L; tem=h>=L and h-L>=inicio[s]; y=0.; vv=0.
            for i in range(p):
                xi=X[s,h,i]
                if xi==0.: continue
                y+=xi*(b0[i]+(la*Fa[k,i]+ld*Fd[k,i] if tem else 0.)); t=0.
                if tem:
                    for j in range(p): t+=(la*la*FA[k,i,j]+(1-la*la)*Sa[i,j]+la*ld*(FB[k,i,j]+FB[k,j,i])+ld*ld*FD[k,i,j]+(1-ld*ld)*Sd[i,j])*X[s,h,j]
                else:
                    for j in range(p): t+=(Sa[i,j]+Sd[i,j])*X[s,h,j]
                vv+=xi*t
            out[s,h]=y; sd[s,h]=np.sqrt(max(vv,0.)); rv[s,h]=Q[k] if tem else R0
            if h%24==0:
                for i in range(p):
                    a[i]*=ra; d[i]*=rd
                    for j in range(p): A[i,j]=ra*ra*A[i,j]+(1-ra*ra)*Sa[i,j]; B[i,j]*=ra*rd; D[i,j]=rd*rd*D[i,j]+(1-rd*rd)*Sd[i,j]
            if h>=max(1,inicio[s]) and np.isfinite(e[s,h]):
                r0=e[s,h]
                for i in range(p): r0-=X[s,h,i]*(b0[i]+a[i]+d[i])
                if h-1>=inicio[s] and np.isfinite(e[s,h-1]):
                    z=e[s,h]-phi*e[s,h-1]; N=f2*R
                    for i in range(p): g[i]=X[s,h,i]-phi*X[s,h-1,i]
                else:
                    z=e[s,h]; N=R
                    for i in range(p): g[i]=X[s,h,i]
                Sg=N
                for i in range(p):
                    t=0.; u=0.
                    for j in range(p): t+=(A[i,j]+B[i,j])*g[j]; u+=(B[j,i]+D[i,j])*g[j]
                    Ka[i]=t; Kd[i]=u; Sg+=g[i]*(t+u); z-=g[i]*(b0[i]+a[i]+d[i])
                m=4*np.sqrt(Sg); z=min(max(z,-m),m)
                for i in range(p):
                    a[i]+=Ka[i]*z/Sg; d[i]+=Kd[i]*z/Sg
                    for j in range(p): A[i,j]-=Ka[i]*Ka[j]/Sg; B[i,j]-=Ka[i]*Kd[j]/Sg; D[i,j]-=Kd[i]*Kd[j]/Sg
                R=lam*R+(1-lam)*min(r0*r0,25*R)
            Fa[k]=a; Fd[k]=d; FA[k]=A; FB[k]=B; FD[k]=D; Q[k]=R
    return out,sd,rv
def filtra(X,e,pr,L,ma=730.,md=45.,inicio=None):
    return _f2(X.astype(np.float32),e.astype(np.float32),pr['b0'],pr['Sa'],pr['Sd'],pr['R0'],pr['phi'],.5**(1/ma),.5**(1/md),int(L),np.zeros(X.shape[0],np.int64) if inicio is None else np.asarray(inicio,np.int64))
