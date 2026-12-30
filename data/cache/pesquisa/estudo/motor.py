"""One filter engine for every continuous variable. regs(var,Z,lat,lon,O) -> (X,e,base,scale): forecast = base + scale*filter(X,e).
Z: dict T,RH,U,V,G [station,hour,model] and C [station,hour] (cloud, ICON); O[station,hour,10] observations. Only forecasts of the same lead enter X; nothing about the place."""
import os,sys,numpy as np,warnings; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import arnes as A,kalman as K,vento as W
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
warnings.simplefilter('ignore')
VAR=('temp','dew','ws','u','v','gust','pres')
def orvalho(T,RH): g=np.log(np.clip(RH,1,100)/100)+17.625*T/(243.04+T); return 243.04*g/(17.625-g)
def camada(nome,ix):
    p=f'{A.R}/{nome}/'; g=lambda k:np.load(p+k+'.npy',mmap_mode='r')[ix]; return dict(T=g('Z_T'),RH=g('Z_RH'),U=g('Z_U'),V=g('Z_V'),G=g('Z_G'),C=g('Z_C')[...,2],PR=g('Z_PR')),np.array(g('obs'))
def regs(var,Z,lat,lon,O):
    ax=lambda a:np.asarray(a,np.float32)[:,:,None,None]; U,V=Z['U'],Z['V']; ws,wd=np.hypot(U[...,2],V[...,2]),W.direcao(U[...,2],V[...,2]); T2=Z['T'][...,2]; TD=orvalho(Z['T'],Z['RH']); gap=T2-TD[...,2]
    if var in('temp','dew','pres'):
        Y={'temp':Z['T'],'dew':TD,'pres':Z['PR']}[var]; k={'temp':0,'dew':1,'pres':5}[var]; o=O.copy(); o[...,0]=O[...,k]; y2=Y[...,2]
        X,e,m=K.regressores(dict(T=np.asarray(Y,np.float32)[:,:,None,:],obs=o,I_dew=ax(y2-gap),I_cloud=ax(Z['C']),I_ws=ax(ws),I_wd=ax(wd)),lat,lon); return X[:,:,0],e[:,:,0],m[:,:,0],np.ones_like(m[:,:,0])
    if var in('ws','gust'):
        mg=np.nanmean(Z['G'],-1)
        if var=='ws': return W.velocidade(U,V,Z['C'],gap,mg,O[...,2],lat,lon)
        X,e,m,s=W.velocidade(U,V,Z['C'],gap,mg,O[...,4],lat,lon); z=lambda a:np.where(np.isfinite(a),a,0.); s2=.7+.2*z(mg); q=(s/s2)[...,None]; X=X*q; b=np.where(np.isfinite(mg),mg,m*1.6)
        X=np.concatenate([X]+[(z(np.clip(Z['G'][...,j]-mg,-8,8))/s2)[...,None] for j in(0,1,2,3,5)],-1).astype(np.float32); return X,((O[...,4]-b)/s2).astype(np.float32),b.astype(np.float32),s2.astype(np.float32)
    a,b,s=W.componentes(U,V,Z['C'],gap,O[...,2],O[...,3],lat,lon); X,e,m=a if var=='u' else b; return X,e,m,s
def _s(a):
    var,nome,ix,la,lo=a; Z,O=camada(nome,ix); X,e,_,_=regs(var,Z,la,lo,O); return K.somas(X,e)
def somas(var,nome='explora_pool',refaz=False,proc=4):
    """cached station-quarter equations of the pool for one variable"""
    f=f'{A.R}/{nome}/somas_{var}.npz'
    if refaz or not os.path.exists(f):
        import piscina as Q; J=Q.info(nome); n=len(J['lat']); B=[np.arange(i,min(n,i+30)) for i in range(0,n,30)]
        with ProcessPoolExecutor(proc,mp_context=get_context('spawn')) as ex: R=list(ex.map(_s,[(var,nome,b,J['lat'][b],J['lon'][b]) for b in B]))
        np.savez(f,**{k:np.concatenate([r[i] for r in R]) for i,k in enumerate(('M','c','q','n'))},fim=R[0][4])
    return dict(np.load(f))
def prior(S,usa,h1,minimo=800): t=S['fim']<=h1; g=lambda x:x[usa][:,t].reshape(-1,*x.shape[2:]); return K.eb(g(S['M']),g(S['c']),g(S['q']),g(S['n']),minimo=minimo)
if __name__=='__main__':
    import time; os.environ['NUMBA_NUM_THREADS']='2'
    for v in sys.argv[1:]: t=time.time(); S=somas(v,refaz=True); print(v,S['M'].shape,'horas por unidade (mediana)',np.median(S['n']),f'{time.time()-t:.0f}s',flush=True)
