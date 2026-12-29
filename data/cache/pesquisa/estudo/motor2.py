"""One feature builder for the trees of every variable, on top of the filter of motor.py. Issue-time rule: at hour h only observations up to h-L enter; forecasts of the same lead (or older) only. No identity, no coordinates."""
import os,sys,json,gc,warnings,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import arnes as A,kalman as K,vento as W,motor as M,agn
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
warnings.simplefilter('ignore')
OBS=dict(temp=0,dew=1,ws=2,gust=4,pres=5)
def alvo(var,O):
    if var in OBS: return O[...,OBS[var]]
    ws,wd=O[...,2],O[...,3]; u,v=W.uv(ws,wd); return np.where(ws==0,0,u if var=='u' else v)
def membros(var,Z):
    """members of the variable [st,h,model] (NaN where the model does not publish it)"""
    if var=='temp': return Z['T']
    if var=='dew': return M.orvalho(Z['T'],Z['RH'])
    if var=='pres': return Z['PR']
    if var=='ws': return np.hypot(Z['U'],Z['V'])
    if var=='gust': return Z['G']
    return Z['U'] if var=='u' else Z['V']
def atributos(var,Z,lat,lon,O,pr,L,lead,meia=270.):
    """returns X[st,h,k], names, anchor, scale, state sd, noise var. Tree target = (obs - anchor)/scale"""
    X0,e,m,esc=M.regs(var,Z,lat,lon,O); c,sd,rv=K.filtra(X0,e,pr,L,meia); an=m+esc*c; an=np.maximum(an,0) if var in('ws','gust') else an; y=alvo(var,O); S,n=y.shape; so,es=A.sol(n,lat,lon); w=2*np.pi; B=np.asarray(membros(var,Z),np.float32); nm=B.shape[-1]; F=[]; N=[]; por=lambda f,x:np.stack([f(x[i]) for i in range(S)])
    def ad(nome,x): F.append(np.broadcast_to(np.asarray(x,np.float32),(S,n))); N.append(nome)
    ad('lead',lead); fc=B+np.stack([por(lambda x:agn.memoria(x,L,12.)[0],y-B[...,q]) for q in range(nm)],-1); ad('std_c',np.nanstd(fc,-1)/esc); ad('range_c',(np.nanmax(fc,-1)-np.nanmin(fc,-1))/esc); ad('models',np.isfinite(B).sum(-1))
    for q in range(nm): ad('dc_'+A.M7[q],(fc[...,q]-an)/esc)
    ad('k_corr',c); ad('k_sd',sd); ad('k_ruido',np.sqrt(rv)); res=(y-an)/esc
    for q,hl in(('3',3.),('12',12.),('40',40.)):
        z=[agn.memoria(res[i],L,hl) for i in range(S)]; ad('mem_h'+q,np.stack([a for a,_,_ in z])); ad('mem_all'+q,np.stack([b for _,_,b in z]))
        if q=='12': ad('n_mem',np.stack([b for _,b,_ in z]))
    ad('err_size',por(lambda x:agn.memoria(np.abs(x),L,20.)[0],res)); ad('err_day',A.media_nan([A.atras(res,L+j) for j in range(24)],8))
    for a,x in(('hour_sin',np.sin(so*w/24)),('hour_cos',np.cos(so*w/24)),('hour_sin2',np.sin(so*w/12)),('hour_cos2',np.cos(so*w/12)),('season_sin',np.sin(es*w)),('season_cos',np.cos(es*w)),('solar_hour',so)): ad(a,x)
    T=np.nanmean(Z['T'],-1); u,v=Z['U'][...,2],Z['V'][...,2]; P=dict(gap=Z['T'][...,2]-M.orvalho(Z['T'][...,2],Z['RH'][...,2]),cloud=Z['C'],rad=Z['SR'],pres=Z['PR'][...,2],ws=np.hypot(u,v),u=u,v=v,gust=Z['G'][...,2])
    ad('base',an); ad('db24',m-A.atras(m,24)); ad('db3',m-A.atras(m,3)); ad('temp',T); ad('dt24',T-A.atras(T,24)); [ad(k,x) for k,x in P.items()]
    for k,x in(*P.items(),('b',m)): ad('dev_'+k,x-A.media_nan([A.atras(x,24*j) for j in range(1,15)],3))
    ad('dp24',P['pres']-A.atras(P['pres'],24)); ad('rad_6h',A.media_nan([A.atras(P['rad'],j) for j in range(6)])); ad('cape',Z['CAPE']); ad('gfs_cloud',Z['CG']); return np.stack(F,-1),N,an.astype(np.float32),esc.astype(np.float32),sd,rv
def camada(nome,ix):
    Z,O=M.camada(nome,ix); g=lambda k:np.load(f'{A.R}/{nome}/{k}.npy',mmap_mode='r')[ix]; Z.update(SR=np.asarray(g('Z_SR'))[...,0],CAPE=np.asarray(g('Z_CAPE'))[...,0],CG=np.asarray(g('Z_C')[...,1])); return Z,O
def cidades(l,nome='explora_ms'):
    """Z,O of the 14 cities at fixed lead l (0,1,2)"""
    D=A.carrega(nome,chaves=['WS','WD','WG','RH','I_ws','I_wd','I_gust','I_cloud','I_dew','I_pres','I_rad','G_cape','G_cloud','T','obs']); q=lambda k:D[k][:,:,l,0]; ws,wd=D['WS'][:,:,l,:7].copy(),D['WD'][:,:,l,:7].copy(); ws[...,2]=q('I_ws'); wd[...,2]=q('I_wd'); U,V=W.uv(ws,wd); G=D['WG'][:,:,l,:7].copy(); G[...,2]=q('I_gust'); T=D['T'][:,:,l]; td=q('I_dew'); RH=D['RH'][:,:,l,:7].copy(); RH[...,2]=100*np.exp(17.625*td/(243.04+td)-17.625*T[...,2]/(243.04+T[...,2])); PR=np.full_like(T,np.nan); PR[...,2]=q('I_pres')
    return dict(T=T,RH=RH,U=U,V=V,G=G,C=q('I_cloud'),PR=PR,SR=q('I_rad'),CAPE=q('G_cape'),CG=q('G_cloud')),D['obs']
def _bloco(a):
    var,nome,ix,la,lo,pr,passo,sai=a; Z,O=camada(nome,ix); X,N,an,esc,sd,rv=atributos(var,Z,la,lo,O,pr,24,0.); y=(alvo(var,O)-an)/esc; n=y.shape[1]; h=np.arange(n); L=[]
    for j,s in enumerate(ix): ok=np.isfinite(y[j])&(h%passo==j%passo)&(h>=14*24); L.append((X[j,ok],y[j,ok],np.full(ok.sum(),s,np.int16),h[ok].astype(np.int32),an[j,ok],esc[j,ok],np.sqrt(sd[j,ok]**2+rv[j,ok])))
    np.savez(sai,**{k:np.concatenate([l[i] for l in L]).astype(np.float32 if k not in('s','h') else np.int32) for i,k in enumerate(('X','y','s','h','an','esc','dp'))}); return sai,N
def linhas(var,pr=None,nome='explora_pool',passo=3,refaz=False,proc=5):
    d=f'{A.R}/linhas_pool/{nome}_{var}_p{passo}'; os.makedirs(d,exist_ok=True); ks=('X','y','s','h','an','esc','dp')
    if refaz or not os.path.exists(d+'/dp.npy'):
        import piscina as Q; J=Q.info(nome); usa=np.flatnonzero(J['usa']); B=[usa[i:i+20] for i in range(0,len(usa),20)]; os.environ['NUMBA_NUM_THREADS']='3'
        with ProcessPoolExecutor(proc,mp_context=get_context('spawn')) as ex: R=list(ex.map(_bloco,[(var,nome,b,J['lat'][b],J['lon'][b],pr,passo,f'{d}/b{i}.npz') for i,b in enumerate(B)]))
        for k in ks: np.save(f'{d}/{k}.npy',np.concatenate([np.load(r[0])[k] for r in R])); gc.collect()
        json.dump(R[0][1],open(d+'/nomes.json','w')); [os.remove(r[0]) for r in R]
    return {k:np.load(f'{d}/{k}.npy',mmap_mode='r' if k=='X' else None) for k in ks},json.load(open(d+'/nomes.json'))
if __name__=='__main__':
    import piscina as Q,time; J=Q.info(); lim=A.hora(2025,2,1)-A.EMBARGO
    for v in sys.argv[1:]: t=time.time(); R,N=linhas(v,M.prior(M.somas(v),J['usa'],lim),refaz=True); print(v,R['X'].shape,len(N),'MAE do filtro',np.abs(R['y']*R['esc']).mean().round(3),f'{time.time()-t:.0f}s',flush=True)
