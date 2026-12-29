"""Pool rows on top of the hierarchical filter. somas_pool(): cached station-quarter equations -> prior for any subset of stations and any date limit; linhas2(): tree rows of the pool."""
import json,os,sys,numpy as np,pickle,gc
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import arnes as A,piscina as Q,kalman as K,agn2
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context  # spawn: numba's thread layer does not survive a fork of a process that already used it
def _s(a):
    camada,ix=a; J=Q.info(camada); X,e,_=K.regressores(Q.mini(camada,ix),J['lat'][ix],J['lon'][ix]); return K.somas(X[:,:,0],e[:,:,0])
def somas_pool(camada='explora_pool',refaz=False):
    f=f'{A.R}/{camada}/somas.npz'
    if refaz or not os.path.exists(f):
        J=Q.info(camada); n=len(J['lat']); B=[np.arange(i,min(n,i+30)) for i in range(0,n,30)]; R=[_s((camada,b)) for b in B]; np.savez(f,**{k:np.concatenate([r[i] for r in R]) for i,k in enumerate(('M','c','q','n'))},fim=R[0][4])
    return dict(np.load(f))
def prior_pool(S,usa,h1):
    """usa: boolean mask of stations; quarters that end after h1 are left out"""
    t=S['fim']<=h1; g=lambda x:x[usa][:,t].reshape(-1,*x.shape[2:]); return K.eb(g(S['M']),g(S['c']),g(S['q']),g(S['n']))
def _bloco(a):
    camada,ix,passo,sai,pr,meia=a; J=Q.info(camada); D=Q.mini(camada,ix); X,N,an,mu=agn2.atributos(D,J['lat'][ix],J['lon'][ix],pr,meia,lead0=True); y=D['obs'][...,0]-an[...,0]; n=y.shape[1]; h=np.arange(n); L=[]
    for j,s in enumerate(ix): ok=np.isfinite(y[j])&(h%passo==j%passo)&(h>=14*24); L.append((X[j,ok,0],y[j,ok],np.full(ok.sum(),s,np.int16),h[ok].astype(np.int32),an[j,ok,0]))
    X,y,s,h,an=(np.concatenate([l[k] for l in L]) for k in range(5)); np.savez(sai,X=X,y=y.astype(np.float32),s=s,h=h,an=an); return sai,N,len(y)
def linhas2(pr,camada='explora_pool',passo=3,meia=270.,refaz=False,nome='k'):
    d=f'{A.R}/linhas_pool/{camada}_{nome}_p{passo}'; os.makedirs(d,exist_ok=True)
    if refaz or not os.path.exists(d+'/an.npy'):
        U=np.flatnonzero(Q.info(camada)['usa']); os.environ['NUMBA_NUM_THREADS']='3'
        with ProcessPoolExecutor(5,mp_context=get_context('spawn')) as ex: R=list(ex.map(_bloco,[(camada,U[i:i+20],passo,f'{d}/b{i}.npz',pr,meia) for i in range(0,len(U),20)]))
        for k in('X','y','s','h','an'): np.save(f'{d}/{k}.npy',np.concatenate([np.load(r[0])[k] for r in R])); gc.collect()
        json.dump(R[0][1],open(d+'/nomes.json','w')); [os.remove(r[0]) for r in R]
    return {k:np.load(f'{d}/{k}.npy',mmap_mode='r' if k=='X' else None) for k in('X','y','s','h','an')},json.load(open(d+'/nomes.json'))
