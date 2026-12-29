"""Raw inputs for the from-scratch model: only public forecasts, the clock and the station's own past errors against the plain mean of the models. No filter, no trees, nothing about the place.
atributos_crus(var,Z,lat,lon,O,L) -> X[st,h,k], names, base (mean of the models), scale. Issue rule: observations up to h-L only."""
import os,sys,json,gc; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')); import arnes as A,numpy as np,motor as M,motor2 as M2,agn,vento as W,warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
warnings.simplefilter('ignore')
def atributos_crus(var,Z,lat,lon,O,L):
    B=np.asarray(M2.membros(var,Z),np.float32); y=M2.alvo(var,O); S,n=y.shape; nm=B.shape[-1]; m=np.nanmean(B,-1); mw=np.nanmean(np.hypot(Z['U'],Z['V']),-1); z0=lambda a:np.where(np.isfinite(a),a,0.); esc=np.ones_like(m) if var in('temp','dew','pres') else (.7+.2*z0(m) if var in('ws','gust') else .7+.2*z0(mw)); so,es=A.sol(n,lat,lon); w=2*np.pi; F=[]; N=[]
    def ad(nome,x): F.append(np.broadcast_to(np.asarray(x,np.float32),(S,n))); N.append(nome)
    for q in range(nm): ad('d_'+A.M7[q],(B[...,q]-m)/esc)
    ad('std',np.nanstd(B,-1)/esc); ad('range',(np.nanmax(B,-1)-np.nanmin(B,-1))/esc); res=(y-m)/esc
    for q,hl in(('3',3.),('12',12.),('40',40.)):
        z=[agn.memoria(res[i],L,hl) for i in range(S)]; ad('mem_h'+q,np.stack([a for a,_,_ in z])); ad('mem_all'+q,np.stack([b for _,_,b in z]))
    ad('err_size',np.stack([agn.memoria(np.abs(res[i]),L,20.)[0] for i in range(S)])); ad('err_day',A.media_nan([A.atras(res,L+j) for j in range(24)],8))
    for a,x in(('hour_sin',np.sin(so*w/24)),('hour_cos',np.cos(so*w/24)),('hour_sin2',np.sin(so*w/12)),('hour_cos2',np.cos(so*w/12)),('season_sin',np.sin(es*w)),('season_cos',np.cos(es*w)),('solar_hour',so)): ad(a,x)
    T=np.nanmean(Z['T'],-1); u,v=Z['U'][...,2],Z['V'][...,2]; P=dict(gap=Z['T'][...,2]-M.orvalho(Z['T'][...,2],Z['RH'][...,2]),cloud=Z['C'],rad=Z['SR'],pres=Z['PR'][...,2],ws=np.hypot(u,v),u=u,v=v,gust=Z['G'][...,2])
    ad('base',m); ad('db24',m-A.atras(m,24)); ad('db3',m-A.atras(m,3)); ad('temp',T); ad('dt24',T-A.atras(T,24)); [ad(k,x) for k,x in P.items()]
    for k,x in(*P.items(),('b',m)): ad('dev_'+k,x-A.media_nan([A.atras(x,24*j) for j in range(1,15)],3))
    ad('dp24',P['pres']-A.atras(P['pres'],24)); ad('rad_6h',A.media_nan([A.atras(P['rad'],j) for j in range(6)])); ad('cape',Z['CAPE']); ad('gfs_cloud',Z['CG']); return np.stack(F,-1),N,m.astype(np.float32),esc.astype(np.float32),y
def _b(a):
    var,ix,la,lo,passo,sai=a; Z,O=M2.camada('explora_pool',ix); X,N,m,esc,y=atributos_crus(var,Z,la,lo,O,24); r=(y-m)/esc; n=y.shape[1]; h=np.arange(n); L=[]
    for j,s in enumerate(ix): ok=np.isfinite(r[j])&(h%passo==j%passo)&(h>=14*24); L.append((X[j,ok],r[j,ok],np.full(ok.sum(),s),h[ok],m[j,ok],esc[j,ok]))
    np.savez(sai,**{k:np.concatenate([l[i] for l in L]).astype(np.float32 if k not in('s','h') else np.int32) for i,k in enumerate(('X','y','s','h','an','esc'))}); return sai,N
if __name__=='__main__':
    import piscina as Q,time; J=Q.info(); usa=np.flatnonzero(J['usa']); os.environ['NUMBA_NUM_THREADS']='2'
    for var in sys.argv[1:]:
        t=time.time(); d=f'{A.R}/linhas_pool/cru_{var}_p3'; os.makedirs(d,exist_ok=True); B=[usa[i:i+20] for i in range(0,len(usa),20)]
        with ProcessPoolExecutor(3,mp_context=get_context('spawn')) as ex: R=list(ex.map(_b,[(var,b,J['lat'][b],J['lon'][b],3,f'{d}/b{i}.npz') for i,b in enumerate(B)]))
        for k in('X','y','s','h','an','esc'): np.save(f'{d}/{k}.npy',np.concatenate([np.load(r[0])[k] for r in R])); gc.collect()
        json.dump(R[0][1],open(d+'/nomes.json','w')); [os.remove(r[0]) for r in R]; q=np.load(d+'/y.npy'); e=np.load(d+'/esc.npy'); print(var,np.load(d+'/X.npy',mmap_mode='r').shape,len(R[0][1]),'MAE da media dos modelos',np.abs(q*e).mean().round(3),f'{time.time()-t:.0f}s',flush=True)
        C={}
        for l in range(3):
            Z,O=M2.cidades(l); X,N,m,esc,y=atributos_crus(var,Z,A.LAT,A.LON,O,24*(l+1))
            if not C: C=dict(X=np.full((14,X.shape[1],3,X.shape[2]),np.nan,np.float32),an=np.full((14,X.shape[1],3),np.nan,np.float32),esc=np.full((14,X.shape[1],3),np.nan,np.float32),y=y.astype(np.float32),nomes=np.array(N))
            C['X'][:,:,l]=X; C['an'][:,:,l]=m; C['esc'][:,:,l]=esc
        assert N==R[0][1]; np.savez(f's5/cid_cru_{var}.npz',**C); print(var,'cidades prontas',f'{time.time()-t:.0f}s',flush=True)
