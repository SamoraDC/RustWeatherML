"""Online aggregation with delayed feedback (own implementation). Experts E[c,h,l,k], truth y[c,h]. For (h, lead l) only errors of hours <= h-24*(l+1) are used, i.e. what is known at issue.
Losses: absolute error with the gradient trick, regret r_k = sign(p-y)*(p-x_k). Experts missing at an hour sleep (regret 0, weight renormalised).
BOA   (Wintenberger 2017): w ~ eta*exp(eta*Rreg), eta=min(1/(2B), sqrt(ln K/V)), Rreg += r-eta*r^2, V += r^2, B = running max |r|.
MLpol (Gaillard, Stoltz, van Erven 2014): w ~ eta*max(R,0), eta=1/(B^2+sum r^2).
lam < 1 multiplies R, Rreg and V every hour (forgetting). pooled=True: one weight vector per lead for all cities; False: one per city and lead. No tuning."""
import numpy as np,numba as nb
@nb.njit(cache=True)
def agrega(E,y,h0,metodo,pooled,lam):
    nc,n,nl,K=E.shape; P=np.full((nc,n,nl),np.nan); W=np.full((nc,n,nl,K),np.nan); ng=1 if pooled else nc
    for l in range(nl):
        atraso=24*(l+1); R=np.zeros((ng,K)); Rg=np.zeros((ng,K)); V=np.zeros((ng,K)); Bm=np.full((ng,K),1e-9); w=np.zeros(K)
        for h in range(h0,n):
            j=h-atraso
            if j>=h0:
                for g in range(ng):
                    if lam<1.: R[g]*=lam; Rg[g]*=lam; V[g]*=lam
                for c in range(nc):
                    g=0 if pooled else c
                    if np.isfinite(y[c,j]) and np.isfinite(P[c,j,l]):
                        s=1. if P[c,j,l]>y[c,j] else -1.
                        for k in range(K):
                            x=E[c,j,l,k]
                            if np.isfinite(x):
                                r=s*(P[c,j,l]-x); V[g,k]+=r*r; R[g,k]+=r
                                if abs(r)>Bm[g,k]: Bm[g,k]=abs(r)
                                eta=min(1/(2*Bm[g,k]),np.sqrt(np.log(K)/max(V[g,k],1e-12))); Rg[g,k]+=r-eta*r*r
            for c in range(nc):
                g=0 if pooled else c; m=-1e300; tot=0.
                if metodo==0:
                    for k in range(K):
                        eta=min(1/(2*Bm[g,k]),np.sqrt(np.log(K)/max(V[g,k],1e-12))); w[k]=np.log(eta)+eta*Rg[g,k] if V[g,k]>0 else -1e200
                        if np.isfinite(E[c,h,l,k]) and w[k]>m: m=w[k]
                    for k in range(K):
                        w[k]=(np.exp(w[k]-m) if m>-1e199 else 1.) if np.isfinite(E[c,h,l,k]) else 0.; tot+=w[k]
                else:
                    for k in range(K): w[k]=max(R[g,k],0.)/(Bm[g,k]**2+V[g,k]) if np.isfinite(E[c,h,l,k]) else 0.; tot+=w[k]
                    if tot<=0:
                        for k in range(K): w[k]=1. if np.isfinite(E[c,h,l,k]) else 0.; tot+=w[k]
                if tot>0:
                    p=0.
                    for k in range(K):
                        w[k]/=tot; W[c,h,l,k]=w[k]
                        if w[k]>0: p+=w[k]*E[c,h,l,k]
                    P[c,h,l]=p
    return P,W
VAR={'boa_cid':(0,False,1.),'boa_pool':(0,True,1.),'mlpol_cid':(1,False,1.),'mlpol_pool':(1,True,1.),'boa30_cid':(0,False,.5**(1/(24*30))),'boa30_pool':(0,True,.5**(1/(24*30)))}
