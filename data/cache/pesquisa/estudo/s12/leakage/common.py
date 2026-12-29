"""Shared pieces of the leakage lens. Imports the REAL modules of the study (no re-implementation), never writes outside this folder."""
import os,sys; H='/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo'; os.environ['NUMBA_CACHE_DIR']=H+'/s12/leakage/numba_cache'; os.environ['CUDA_VISIBLE_DEVICES']=''; os.chdir(H)
sys.path[:0]=[H,H+'/s8']
import warnings; warnings.simplefilter('ignore')
import numpy as np,json,torch,arnes as A,piscina as Q,motor as M,motor2 as M2,kalman as K,agn,ma,ma2,crua,dados_ma as D
A.registra=lambda *a,**k:(_ for _ in ()).throw(RuntimeError('the ledger is read-only for this lens')); torch.set_num_threads(int(os.environ.get('FIOS','2')))
A0=D.A0; LIM=D.LIM; a2=A0//24; J=Q.info(); U=np.flatnonzero(J['usa'])
def dtab(var): return f"{A.R}/linhas_pool/"+(f'{var}_p3' if var.startswith('cru_') else f'explora_pool_{var}_p3')+'/'
def scale(var,keep=None):
    """me, dp, ey exactly as dados_ma.carrega; keep = optional station mask (stations allowed to enter the statistics)"""
    d=dtab(var); N=json.load(open(d+'nomes.json')); s,h,y=(np.load(d+k+'.npy') for k in('s','h','y')); X=np.load(d+'X.npy',mmap_mode='r'); ix=[i for i,n in enumerate(N) if n not in('lead','models')]; tr=h<LIM*24
    if keep is not None: tr=tr&keep[s]
    am=np.asarray(X[np.flatnonzero(tr)[::9]])[:,ix]; return np.nanmean(am,0),np.nanstd(am,0)+1e-6,float(y[tr].std()),[N[i] for i in ix],ix
def net(f):
    e=torch.load(f,map_location='cpu',weights_only=False); st=e['est']; k=st['c1.weight'].shape[1]; m=ma2.MA(k,**{q:v for q,v in e['kw'].items() if q in('H','p','queda','pesos')}); m.load_state_dict(st); m.eval(); return m,e
def rows(X,r,ix_pos,passo=3):
    """pool rows [station,hour,k] -> dense [station,day,8,k], same slots as crua._b (hour % 3 == position in its block of 20 % 3)"""
    S,n=r.shape; nd=n//24; Z=np.zeros((S,nd,8,X.shape[-1]),np.float32); Y=np.zeros((S,nd,8),np.float32); Mk=np.zeros_like(Y); h=np.arange(n)
    for j in range(S): ok=np.isfinite(r[j])&(h%passo==ix_pos[j]%passo)&(h>=14*24); q=h[ok]; Z[j,q//24,(q%24)//3]=X[j,ok]; Y[j,q//24,(q%24)//3]=r[j,ok]; Mk[j,q//24,(q%24)//3]=1
    return Z,Y,Mk
def norm(X,me,dp): return np.nan_to_num(np.clip((X-me)/dp,-5,5)).astype(np.float32)
@torch.no_grad()
def run(m,Z,Y,Mk,**k): a,s=m(torch.from_numpy(Z),torch.from_numpy(Y),torch.from_numpy(Mk),**k); return a.numpy(),s.numpy()
