"""Regressors of the hierarchical filter for wind speed and for the two wind components. Same rules as kalman.regressores: model forecasts of the same lead only, nothing about the place."""
import numpy as np,warnings; import arnes as A
warnings.simplefilter('ignore')
def uv(ws,wd): r=np.radians(wd); return -ws*np.sin(r),-ws*np.cos(r)
def comuns(so,cloud,gap):
    w=2*np.pi/24; z=lambda a:np.where(np.isfinite(a),a,0.); return np.cos(so*w),np.sin(so*w),np.cos(2*so*w),np.sin(2*so*w),z(cloud/100-.5),z(np.clip((gap-8)/8,-1,4))
NV=['um','s','c1','s1','c2','s2','s_c1','s_s1','cos','sen','cos2','sen2','cos_c1','sen_c1','nuvem','nuvem_c1','seco','rajada','ds3']
def velocidade(U,V,cloud,gap,gust,obs_ws,lat,lon):
    """U,V[station,hour,model] m/s. Returns x, e (both divided by the noise scale), mean speed, scale"""
    nc,n,nm=U.shape; so,_=A.sol(n,lat,lon); c1,s1,c2,s2,q,g=comuns(so,cloud,gap); S=np.hypot(U,V); m=np.nanmean(S,-1); u,v=np.nanmean(U,-1),np.nanmean(V,-1); k=np.maximum(np.hypot(u,v),.1); co,se=u/k,v/k; f=m/3; z=lambda a:np.where(np.isfinite(a),a,0.); s_=(m-3)/3
    L=[np.ones_like(m),s_,c1,s1,c2,s2,s_*c1,s_*s1,f*co,f*se,f*(co*co-se*se),f*2*co*se,f*co*c1,f*se*c1,q,q*c1,g,np.clip((gust-m)/3,-1,5),np.clip((m-A.atras(m,3))/3,-3,3)]+[np.clip(S[...,j]-m,-6,6) for j in range(nm)]
    esc=.5+.2*z(m); X=np.stack([z(a)/esc for a in L],-1).astype(np.float32); return X,((obs_ws-m)/esc).astype(np.float32),m.astype(np.float32),esc.astype(np.float32)
def componentes(U,V,cloud,gap,obs_ws,obs_wd,lat,lon):
    """returns (Xu,eu,u),(Xv,ev,v). Calm hours count as zero wind; variable direction as missing"""
    nc,n,nm=U.shape; so,_=A.sol(n,lat,lon); c1,s1,c2,s2,q,g=comuns(so,cloud,gap); u,v=np.nanmean(U,-1),np.nanmean(V,-1); ou,ov=uv(obs_ws,obs_wd); calm=obs_ws==0; ou=np.where(calm,0,ou); ov=np.where(calm,0,ov); z=lambda a:np.where(np.isfinite(a),a,0.); esc=.7+.2*z(np.hypot(u,v)); base=[np.ones_like(u),u/3,v/3,c1,s1,c2,s2,u*c1/3,u*s1/3,v*c1/3,v*s1/3,q,g]; R=[]
    for W,w,o in((U,u,ou),(V,v,ov)): X=np.stack([z(a)/esc for a in base+[np.clip(W[...,j]-w,-6,6) for j in range(nm)]],-1).astype(np.float32); R.append((X,((o-w)/esc).astype(np.float32),w.astype(np.float32)))
    return R[0],R[1],esc.astype(np.float32)
def erro_ang(a,b): return np.abs((a-b+180)%360-180)
def direcao(u,v): return np.degrees(np.arctan2(-u,-v))%360
