"""H-P1a and H-P1b: which hours of each model are native, and what the difference trick wins. Pool, 0-6 h series and cities at fixed leads."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')); import arnes as A,numpy as np
rng=np.random.default_rng(0); T=np.load(A.R+'/explora_pool/Z_T.npy',mmap_mode='r'); O=np.load(A.R+'/explora_pool/obs.npy',mmap_mode='r'); print('pool',T.shape,O.shape); ix=np.sort(rng.choice(T.shape[0],90,False)); T=np.asarray(T[ix]); O=np.asarray(O[ix]); O=O[...,0] if O.ndim==3 else O; C=np.load(A.R+'/explora/T.npy'); Oc=np.load(A.R+'/explora/obs.npy')[...,0]
def interp(x,passo):
    """linear in time between hours multiple of `passo` (axis 1)"""
    n=x.shape[1]; h=np.arange(n); a=h//passo*passo; b=np.minimum(a+passo,(n-1)//passo*passo); w=((h-a)/passo).astype(np.float32); w=w.reshape((1,-1)+(1,)*(x.ndim-2)); return x[:,a]*(1-w)+x[:,b]*w
def hermite(x,passo):
    """what Open-Meteo documents: hermite spline through the native hours"""
    n=x.shape[1]; h=np.arange(n); u=(n-1)//passo*passo; c=lambda k:np.clip(k,0,u); b=h//passo*passo; t=((h-b)/passo).astype(np.float32).reshape((1,-1)+(1,)*(x.ndim-2)); A_,B,C_,D=x[:,c(b-passo)],x[:,c(b)],x[:,c(b+passo)],x[:,c(b+2*passo)]; a=-A_/2+3*B/2-3*C_/2+D/2; e=A_-5*B/2+2*C_-D/2; f=-A_/2+C_/2; return ((a*t+e)*t+f)*t+B
print('erro medio (C) de reconstruir cada modelo a partir das proprias horas nativas, fora delas: perto de zero = interpolado')
for nome,X in(('pool 0-6 h',T),('cidades dia 1',C[:,:,0])):
    h=np.arange(X.shape[1])
    for m,n in enumerate(A.M7):
        s=[]
        for p in(3,6): k=h%p!=0; s.append(f"{p}h: linear {np.nanmean(np.abs(interp(X[...,m],p)-X[...,m])[:,k]):.3f} hermite {np.nanmean(np.abs(hermite(X[...,m],p)-X[...,m])[:,k]):.3f}")
        print(f'  {nome:14}{n:26}',' | '.join(s))
