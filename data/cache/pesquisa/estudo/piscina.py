"""Training rows from the station pool (0-6 h forecasts of 618 stations) and the transfer experiment to 24-72 h at cities never seen.
rows(): station-agnostic features of every usable pool station, 1 of `passo` hours, cached as float32 in dados/linhas_pool/<tier>."""
import json,os,sys,numpy as np,gc
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import arnes as A,agn
from concurrent.futures import ProcessPoolExecutor
def km(a,b,c,d):
    a,b,c,d=map(np.radians,(a,b,c,d)); return 6371*2*np.arcsin(np.sqrt(np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2))
def info(camada='explora_pool'): j=json.load(open(f'{A.R}/{camada}/pool.json')); return {k:np.array(v) for k,v in j.items() if k!='qc'}
def mini(camada,ix):
    """D-like dict (single 'lead' = the 0-6 h series) for the stations ix"""
    p=f'{A.R}/{camada}/'; g=lambda k:np.load(p+k+'.npy',mmap_mode='r')[ix]; T=g('Z_T'); RH=g('Z_RH')[...,2]; U,V=g('Z_U')[...,2],g('Z_V')[...,2]; C=g('Z_C'); t=T[...,2]; z=np.log(np.clip(RH,1,100)/100)+17.625*t/(243.04+t); e=lambda x:np.asarray(x,np.float32)[:,:,None,None]
    return dict(T=np.asarray(T)[:,:,None,:],obs=np.array(g('obs')),I_dew=e(243.04*z/(17.625-z)),I_cloud=e(C[...,2]),I_ws=e(np.hypot(U,V)),I_wd=e(np.degrees(np.arctan2(-U,-V))%360),I_gust=e(g('Z_G')[...,2]),I_pres=e(g('Z_PR')[...,2]),I_rad=np.asarray(g('Z_SR'),np.float32)[:,:,None,:],G_cape=np.asarray(g('Z_CAPE'),np.float32)[:,:,None,:],G_cloud=e(C[...,1]))
def _bloco(a):
    camada,ix,passo,sai=a; J=info(camada); D=mini(camada,ix); X,N,an,mu=agn.atributos(D,J['lat'][ix],J['lon'][ix],lead0=True); y=D['obs'][...,0]-an[...,0]; n=y.shape[1]; h=np.arange(n)
    L=[]
    for j,s in enumerate(ix): ok=np.isfinite(y[j])&(h%passo==j%passo)&(h>=14*24); L.append((X[j,ok,0],y[j,ok],np.full(ok.sum(),s,np.int16),h[ok].astype(np.int32),an[j,ok,0]))
    X,y,s,h,an=(np.concatenate([l[k] for l in L]) for k in range(5)); np.savez(sai,X=X,y=y.astype(np.float32),s=s,h=h,an=an); return sai,N,len(y)
def linhas(camada='explora_pool',passo=3,refaz=False):
    d=f'{A.R}/linhas_pool/{camada}_p{passo}'; os.makedirs(d,exist_ok=True)
    if refaz or not os.path.exists(d+'/X.npy'):
        J=info(camada); U=np.flatnonzero(J['usa']); B=[U[i:i+20] for i in range(0,len(U),20)]
        with ProcessPoolExecutor(6) as ex: R=list(ex.map(_bloco,[(camada,b,passo,f'{d}/b{i}.npz') for i,b in enumerate(B)]))
        for k in('X','y','s','h','an'): np.save(f'{d}/{k}.npy',np.concatenate([np.load(r[0])[k] for r in R])); gc.collect()
        json.dump(R[0][1],open(d+'/nomes.json','w')); [os.remove(r[0]) for r in R]
    return {k:np.load(f'{d}/{k}.npy',mmap_mode='r' if k=='X' else None) for k in('X','y','s','h','an')},json.load(open(d+'/nomes.json'))

def cidades_ms(chaves=('T','obs','I_dew','I_cloud','I_ws','I_wd','I_gust','I_pres','I_rad','G_cape','G_cloud')):
    """the 14 cities at fixed leads, wind in m/s whatever the unit on disk"""
    D=A.carrega(chaves=list(chaves)); k=3.6 if np.nanmean(D['I_ws'])>6 else 1.; D['I_ws']=D['I_ws']/np.float32(k); D['I_gust']=D['I_gust']/np.float32(k); return D
def longe(grupo,J,raio=150.):
    """pool stations farther than `raio` km from every city of the group"""
    return np.array([min(km(la,lo,A.LAT[c],A.LON[c]) for c in grupo)>raio for la,lo in zip(J['lat'],J['lon'])])
FORA=[(g,set(g)|({0,2,3} if set(g)&{0,2,3} else set())|({10,11,12} if set(g)&{10,12} else set())) for g in A.GRUPOS]
def treina_mista(XA,yA,XB=None,yB=None,par=None,arvores=500,parte=.5,ini=None):
    """trees on rows A (pool) and B (fixed leads); `parte` = share of the total weight given to B"""
    import lightgbm as lgb
    p={**A.GBDT,**(par or {})}; X=XA if XB is None else XB if XA is None else np.concatenate([XA,XB]); y=yA if XB is None else yB if XA is None else np.concatenate([yA,yB]); w=None
    if XA is not None and XB is not None: a,b=len(yA),len(yB); w=np.concatenate([np.full(a,(1-parte)*(a+b)/a,np.float32),np.full(b,parte*(a+b)/b,np.float32)])
    with A.vaga(): return lgb.train(p,lgb.Dataset(X,y,weight=w,init_score=ini,free_raw_data=True),arvores)
