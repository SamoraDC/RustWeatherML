"""The parameter-free repair (H-P1): at non-native hours interpolate the difference to the mean of the truly hourly models."""
import numpy as np,warnings
HORARIOS=[1,2,5]; PASSO={0:3,3:3,4:6,6:6}   # order of arnes.M7: ifs025, gfs, icon, gem, jma, meteofrance, aifs
def linear(x,p):
    n=x.shape[1]; h=np.arange(n); u=(n-1)//p*p; b=np.minimum(h//p*p,u); d=np.minimum(b+p,u); w=((h-b)/p).astype(np.float32).reshape((1,-1)+(1,)*(x.ndim-2)); return x[:,b]*(1-w)+x[:,d]*w
def hermite(x,p):
    n=x.shape[1]; h=np.arange(n); u=(n-1)//p*p; c=lambda k:np.clip(k,0,u); b=h//p*p; t=((h-b)/p).astype(np.float32).reshape((1,-1)+(1,)*(x.ndim-2)); a0,b0,c0,d0=x[:,c(b-p)],x[:,c(b)],x[:,c(b+p)],x[:,c(b+2*p)]; a=-a0/2+3*b0/2-3*c0/2+d0/2; e=a0-5*b0/2+2*c0-d0/2; f=-a0/2+c0/2; return ((a*t+e)*t+f)*t+b0
def media(T,ms=HORARIOS):
    with warnings.catch_warnings(): warnings.simplefilter('ignore'); return np.nanmean(T[...,ms],-1)
def repara(T,como=hermite,base=None):
    """T[place,hour,...,model] -> same shape; only the interpolated hours of the coarse models change; where the repair is not possible the old value stays"""
    H=media(T) if base is None else base; S=T.copy()
    for m,p in PASSO.items(): v=H+como(T[...,m]-H,p); S[...,m]=np.where(np.isfinite(v),v,T[...,m])
    return S
