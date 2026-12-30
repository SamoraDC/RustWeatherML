"""Simplifications of the scale model for the port (all: |r| target, small trees, ONE pooled quantile vector, 3 seeds).
linha_v3 = the feature row production already builds, minus identity (city, lat, lon, elevation); dez = ten inputs fixed from theory: spread, range, jump_std, err_hour, err30, cape, cloud, dev_t, hour (2), season (2); esp = spread and lead only (a non-linear spread-skill curve); lin = no trees: least squares of |r| on spread, range, jump_std, err_hour, err30, err7, sqrt(cape), |dt24|, |dev_t|, season and the 8 solar blocks (20 coefficients)."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/i1')
from comum import *; import time
F=base('v3_visto'); r=np.load(f'{A.R}/explora/obs.npy')[...,0][...,None]-F; ok=np.isfinite(r); nc,n,nl=r.shape; H=np.broadcast_to(np.arange(n)[None,:,None],(nc,n,nl)).reshape(-1); f3=np.broadcast_to(ralo(n)[None,:,None],(nc,n,nl)).reshape(-1); y=np.abs(r).reshape(-1); X=np.load(f'{DIR}/X_v3.npy'); t0=time.time()
N=['lead','hour_sin','hour_cos','hour_sin2','hour_cos2','solar_hour','season_sin','season_cos','spread','range','jump','jump_abs','jump_std','cloud','gfs_cloud','cloud_gap','rad','rad_6h','ws','gust','gap','cape','dt24','dt3','dev_t','err1','err7','err30','err_hour']; ix=lambda *a:[N.index(k) for k in a]
def v3row(): D=A.carrega(chaves=['T','obs','I_dew','I_cloud','I_ws','I_wd','I_gust','I_pres','I_rad','G_cape','G_cloud']); Z,M,_=A.tabela_v3(D,cidade=False); print('v3 row without identity:',len(M)); return Z
def agnrow(): D=A.carrega(chaves=['T','obs','I_dew','I_cloud','I_ws','I_wd','I_gust','I_pres','I_rad','G_cape','G_cloud']); Z,M,_,_=agn.atributos(D,A.LAT,A.LON); print('agnostic row:',len(M)); return Z.astype(np.float32)   # the row of the station-agnostic mean model, as is
def lin():
    c=celulas(); b=np.stack([np.broadcast_to((c==q)[...,None],(nc,n,nl)) for q in range(8)],-1); Z=np.concatenate([X[...,ix('spread','range','jump_std','err_hour','err30','err7')],np.sqrt(np.maximum(X[...,ix('cape')],0)),np.abs(X[...,ix('dt24','dev_t')]),X[...,ix('season_sin','season_cos')],b],-1).astype(np.float32); m=np.nanmean(Z[:,H0:H0+24*200],(0,1,2)); return np.where(np.isfinite(Z),Z,m)
class OLS:
    def __init__(s,Z,y,m): G=Z[m].astype(np.float64); s.b=np.linalg.solve(G.T@G+1e-3*len(G)*np.eye(G.shape[1])*1e-3,G.T@y[m])
    def predict(s,Z,**k): return Z@s.b
for nome in sys.argv[1].split(','):
    aj=(lambda W,y,m,p,sd:OLS(W,y,m)) if nome=='lin' else ajusta
    Z={'dez':lambda:X[...,ix('spread','range','jump_std','err_hour','err30','cape','cloud','dev_t','hour_sin','hour_cos','season_sin','season_cos','lead')],'esp':lambda:X[...,ix('spread','lead')],'linha_v3':v3row,'lin':lin,'linha_agn':agnrow}[nome](); W=Z.reshape(-1,Z.shape[-1]); R=np.zeros((nc,FIM-T0,nl,len(PS)),np.float32)
    for a,b in BL:
        tr=a-A.EMBARGO; tm=np.zeros((nc,n,nl),bool); tm[:,H0:tr]=True; tm&=ok; v=np.isfinite(y)&f3&(H>=H0)&(H<tr)
        for sd in(1,2,3):
            P=np.full(nc*n*nl,np.nan,np.float32)
            with A.vaga():
                for i,j,g in dobras(H0,tr): m=aj(W,y,v&((H<i-g)|(H>=j+g)),{},sd); s=(H>=i)&(H<j); P[s]=m.predict(W[s],num_threads=NAC['num_threads'])
                m=aj(W,y,v,{},sd); s=(H>=tr)&(H<b); P[s]=m.predict(W[s],num_threads=NAC['num_threads'])
            s=np.maximum(P.reshape(nc,n,nl),.15); R[:,a-T0:b-T0]+=(s[:,a:b][...,None]*np.quantile((r/s)[tm],PS)).astype(np.float32)/3
    np.save(f'{DIR}/q_{nome}.npy',R); print(nome,f'{time.time()-t0:.0f}s',flush=True)
