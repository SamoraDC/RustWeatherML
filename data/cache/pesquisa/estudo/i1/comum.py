"""Shared pieces of the interval study (i1). Nothing here is fitted on data newer than the caller allows.
Residual r = observed - forecast. Quantiles are quantiles of r; a band is forecast + quantile."""
import sys,os; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo')
import arnes as A,agn,numpy as np,warnings; warnings.simplefilter('ignore')
DIR='/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/i1'; BASE='/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/base'
H0=A.hora(2024,8,1); FIM=A.hora(2026,2,1); T0=A.hora(2025,5,1); BL=A.blocos((2025,5,1),(2026,2,1),2)
PS=np.array([.01,.025,*np.round(np.arange(.05,.951,.05),2),.975,.99]); I10,I50,I90,I025,I975=[int(np.argmin(abs(PS-p))) for p in(.1,.5,.9,.025,.975)]; IQS=np.array([int(np.argmin(abs(PS-p))) for p in A.QS])
VIZ=lambda g:set(g)|({0,2,3} if set(g)&{0,2,3} else set())|({10,11,12} if set(g)&{10,11,12} else set())
NAC=dict(objective='regression',learning_rate=.03,num_leaves=15,min_data_in_leaf=400,lambda_l2=20.,bagging_fraction=.7,bagging_freq=1,feature_fraction=.6,verbosity=-1,num_threads=int(os.environ.get('FIOS','6')),deterministic=True,force_row_wise=True); NARV=300
def base(v):
    """mean over the seeds that exist (same definition as base/base.py)"""
    import glob; F=sorted(glob.glob(f'{BASE}/{v}_s*.npy')); return np.mean([np.load(f) for f in F],0).astype(np.float32) if F else np.load(f'{BASE}/{v}.npy')
def janela(x,k,w,minimo):
    """mean of the w values ending k hours back (inclusive); NaN when fewer than `minimo` are finite"""
    nc,n=x.shape; ok=np.isfinite(x); cu=np.cumsum(np.pad(np.where(ok,x,0.).astype(np.float64),((0,0),(1,0))),1); cn=np.cumsum(np.pad(ok,((0,0),(1,0))),1); i=np.arange(n)-k; a=np.clip(i-w+1,0,n); b=np.clip(i+1,0,n); q=cn[:,b]-cn[:,a]
    return np.where(q>=minimo,(cu[:,b]-cu[:,a])/np.maximum(q,1),np.nan).astype(np.float32),q
PROPRIAS=('err1','err7','err30','err_hour')   # own recent error size
CALEND=('lead','hour_sin','hour_cos','hour_sin2','hour_cos2','solar_hour','season_sin','season_cos')
def atributos(D,lat=A.LAT,lon=A.LON):
    """Inputs of the error-size model, all known at issue time, no identity. D['F'][city,hour,lead,1] = the out-of-sample forecast whose error is being sized."""
    T=D['T']; nc,n,nl,nm=T.shape; o=D['obs'][...,0]; so,es=A.sol(n,lat,lon); w=2*np.pi; mu=np.nanmean(T,-1); F=[]; N=[]; e_m=o[...,None]-T[:,:,0]
    for l in range(nl):
        k=24*(l+1); f=[]; ad=lambda nome,x:(f.append(np.broadcast_to(np.asarray(x,np.float32),(nc,n))),N.append(nome) if l==0 else None)
        ad('lead',l+1.)
        for a,x in(('hour_sin',np.sin(so*w/24)),('hour_cos',np.cos(so*w/24)),('hour_sin2',np.sin(so*w/12)),('hour_cos2',np.cos(so*w/12)),('solar_hour',so),('season_sin',np.sin(es*w)),('season_cos',np.cos(es*w))): ad(a,x)
        fc=T[:,:,l]+np.stack([np.stack([agn.memoria(e_m[c,:,m],k,12.)[0] for c in range(nc)]) for m in range(nm)],-1); ad('spread',np.nanstd(fc,-1)); ad('range',np.nanmax(fc,-1)-np.nanmin(fc,-1))
        ant=T[:,:,l+1] if l+1<nl else D['TL'][:,:,0]; j=np.nanmean(T[:,:,l]-ant,-1); ad('jump',j); ad('jump_abs',np.abs(j)); ad('jump_std',np.nanstd(T[:,:,l]-ant,-1))
        ci,cg=D['I_cloud'][:,:,l,0],D['G_cloud'][:,:,l,0]; ad('cloud',ci); ad('gfs_cloud',cg); ad('cloud_gap',np.abs(ci-cg)); r=D['I_rad'][:,:,l,0]; ad('rad',r); ad('rad_6h',A.media_nan([A.atras(r,i) for i in range(6)])); ad('ws',D['I_ws'][:,:,l,0]); ad('gust',D['I_gust'][:,:,l,0]); ad('gap',T[:,:,l,2]-D['I_dew'][:,:,l,0]); ad('cape',D['G_cape'][:,:,l,0])
        m=mu[:,:,l]; ad('dt24',m-A.atras(m,24)); ad('dt3',m-A.atras(m,3)); ad('dev_t',m-A.media_nan([A.atras(mu[:,:,0],k+24*d) for d in range(14)],5))
        ab=np.abs(o-D['F'][:,:,l,0]); ad('err1',janela(ab,k,24,8)[0]); ad('err7',janela(ab,k,168,48)[0]); ad('err30',janela(ab,k,720,120)[0]); ad('err_hour',A.media_nan([A.atras(ab,k+24*d+i) for d in range(20) for i in(0,1,23)],10)); F.append(np.stack(f,-1))
    return np.stack(F,2),N
CH=['T','TL','obs','I_dew','I_cloud','I_ws','I_gust','I_rad','G_cape','G_cloud']
def carrega(F): D=A.carrega(chaves=CH); D['F']=F[...,None].astype(np.float32); return D
def celulas(n=17544): return (A.sol(n,A.LAT,A.LON)[0].astype(int)//3)          # 8 blocks of 3 solar hours, as in production
def tabela(z,ok,cel,nl=3,ps=PS):
    """quantiles of z by lead x hour block, pooled over whatever cities are in ok. Returns [lead,block,p]"""
    return np.stack([np.stack([np.quantile(z[...,l][ok[...,l]&(cel==b)],ps) for b in range(8)]) for l in range(nl)])
def aplica(Q,cel,s=None):
    q=np.stack([Q[l][cel] for l in range(Q.shape[0])],2); return (q if s is None else q*s[...,None]).astype(np.float32)
def dobras(h0,h1,k=4,g=A.EMBARGO):
    e=np.linspace(h0,h1,k+1).astype(int); return [(e[i],e[i+1],g) for i in range(k)]
def ralo(n,passo=3): h=np.arange(n); return (h+h//24)%passo==0    # keeps 1 of `passo` hours but every hour of the day over time
def ajusta(X,y,m,par,seed,arv=NARV,peso=None):
    import lightgbm as lgb
    return lgb.train({**NAC,**par,'seed':seed},lgb.Dataset(X[m],y[m]),arv)
if __name__=='__main__':
    F=base('v3_visto'); D=carrega(F); X,N=atributos(D); print(len(N),N); print('finite share',dict(zip(N,np.isfinite(X[:,T0:FIM]).mean((0,1,2)).round(3)))); print('TL lead 4 by model',np.isfinite(D['TL'][:,:,0]).mean((0,1)).round(2)); print('causal',A.testa_causal(atributos,D),A.testa_causal(atributos,D,t0=A.hora(2025,9,17)+5,semente=3)); np.save(f'{DIR}/X_v3.npy',X.astype(np.float32)); r=D['obs'][...,0][...,None]-F
    print('MAE per lead test period',np.nanmean(abs(r[:,T0:FIM]),(0,1)).round(4)); B=A.blocos((2024,8,1),(2026,2,1),2); print('MAE per 2-month block',[round(float(np.nanmean(abs(r[:,a:b]))),3) for a,b in B]); print('bias per 2-month block',[round(float(np.nanmean(r[:,a:b])),3) for a,b in B]); print('MAE per city lead1',dict(zip(A.CID,np.nanmean(abs(r[:,T0:FIM,0]),1).round(3))))
