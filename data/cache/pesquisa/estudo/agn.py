"""Station-agnostic features: no city, latitude, longitude or elevation anywhere.
Anchor A = mean over models of (forecast + that model's own shrunk, exponentially weighted same-hour error at this station).
Everything the trees see is either weather that means the same everywhere, or 'how different is today from the days that formed the anchor'."""
import numpy as np,numba as nb,warnings; import arnes as A
warnings.simplefilter('ignore')
@nb.njit(cache=True)
def _cadeia(e,lam):
    """same-hour chains: C[h]=lam*C[h-24]+e[h] (finite only), N likewise"""
    C=np.zeros(len(e)); N=np.zeros(len(e))
    for h in range(len(e)):
        a=lam*C[h-24] if h>=24 else 0.; b=lam*N[h-24] if h>=24 else 0.
        if np.isfinite(e[h]): a+=e[h]; b+=1.
        C[h]=a; N[h]=b
    return C,N
@nb.njit(cache=True)
def _movel(e,lam):
    """all-hours exponential sums with per-hour decay lam"""
    C=np.zeros(len(e)); N=np.zeros(len(e)); a=b=0.
    for h in range(len(e)):
        a*=lam; b*=lam
        if np.isfinite(e[h]): a+=e[h]; b+=1.
        C[h]=a; N[h]=b
    return C,N
def _em(x,k):
    """value known k hours before each hour; 0 before the start (sums, not data)"""
    y=np.zeros_like(x); y[k:]=x[:len(x)-k]; return y
def memoria(e,k,meia,kappa=3.,ka=48.):
    """[hour] shrunk same-hour mean of e over the past, using only values at hours <= h-k. Neighbouring hours get half weight; prior = all-hours mean, itself shrunk to 0."""
    lam=.5**(1/meia); C,N=_cadeia(e.astype(np.float64),lam); c=_em(C,k)+.5*_em(C,k+1)+.5*lam*_em(C,k+23); n=_em(N,k)+.5*_em(N,k+1)+.5*lam*_em(N,k+23)
    Ca,Na=_movel(e.astype(np.float64),lam**(1/24)); ba=_em(Ca,k)/(_em(Na,k)+ka); return ((c+kappa*ba)/(n+kappa)).astype(np.float32),n.astype(np.float32),ba.astype(np.float32)
def aplica(f,x): return np.stack([f(x[c]) for c in range(x.shape[0])])
FIS={'cloud':'I_cloud','ws':'I_ws','gust':'I_gust','rad':'I_rad','pres':'I_pres'}
def atributos(D,lat,lon,meia=12.,lead0=False,base=None):
    """X[city,hour,lead,k], names, anchor[city,hour,lead], raw mean. D like the tier tables; lead0=True: the single lead is the 0-6 h series and the station's errors are known 24 h back.
    base: optional forecast array [city,hour,model] whose errors feed the memory (default: lead index 0 of T)."""
    T=D['T']; nc,n,nl,nm=T.shape; o=D['obs'][...,0]; so,es=A.sol(n,lat,lon); w=2*np.pi; F=[]; N=[]; AN=[]; ref=T[:,:,0] if base is None else base
    mu=np.nanmean(T,-1); r=np.radians(D['I_wd'][...,0]); u,v=-D['I_ws'][...,0]*np.sin(r),-D['I_ws'][...,0]*np.cos(r); gap=T[...,2]-D['I_dew'][...,0]; e_m=o[...,None]-ref; mur=np.nanmean(ref,-1)
    for l in range(nl):
        k=24*(l+1); f=[]; ad=lambda nome,x:(f.append(np.broadcast_to(np.asarray(x,np.float32),(nc,n))),N.append(nome) if l==0 else None)
        bm=np.stack([np.stack([memoria(e_m[c,:,m],k,meia)[0] for c in range(nc)]) for m in range(nm)],-1); fc=T[:,:,l]+bm; anc=np.nanmean(fc,-1); AN.append(anc)
        ad('lead',0. if lead0 else l+1.); ad('std_c',np.nanstd(fc,-1)); ad('range_c',np.nanmax(fc,-1)-np.nanmin(fc,-1)); ad('models',np.isfinite(T[:,:,l]).sum(-1))
        for m in range(nm): ad('dc_'+A.M7[m],fc[:,:,m]-anc)
        res=o-aplica(lambda x:x,mur); 
        for q,hl in(('3',3.),('12',12.),('40',40.)):
            z=[memoria(res[c],k,hl) for c in range(nc)]; ad('mem_h'+q,np.stack([a for a,_,_ in z])-(anc-mu[:,:,l])); ad('mem_all'+q,np.stack([b for _,_,b in z])) if q!='12' else (ad('n_mem',np.stack([b for _,b,_ in z])),ad('mem_all12',np.stack([b for _,_,b in z])))
        ad('anchor_shift',anc-mu[:,:,l]); en=o-(mur+np.stack([memoria(res[c],24,meia)[0] for c in range(nc)])); ad('err_size',np.stack([memoria(np.abs(en[c]),k,20.)[0] for c in range(nc)])); ad('err_day',np.stack([A.media_nan([A.atras(en,k+j)[c] for j in range(24)],8) for c in range(nc)]))
        for a,x in(('hour_sin',np.sin(so*w/24)),('hour_cos',np.cos(so*w/24)),('hour_sin2',np.sin(so*w/12)),('hour_cos2',np.cos(so*w/12)),('season_sin',np.sin(es*w)),('season_cos',np.cos(es*w)),('solar_hour',so)): ad(a,x)
        ad('temp',anc); ad('dt24',mu[:,:,l]-A.atras(mu[:,:,l],24)); ad('dt3',mu[:,:,l]-A.atras(mu[:,:,l],3)); 
        P={kk:D[vv][:,:,l,0] for kk,vv in FIS.items()}; P0={kk:D[vv][:,:,0,0] for kk,vv in FIS.items()}; P.update(gap=gap[:,:,l],u=u[:,:,l],v=v[:,:,l]); P0.update(gap=gap[:,:,0],u=u[:,:,0],v=v[:,:,0])
        for kk in P: ad(kk,P[kk]); 
        for kk in(*P,'t'):  # today minus the days that formed the anchor
            x,x0=(mu[:,:,l],mur) if kk=='t' else (P[kk],P0[kk]); x0=np.where(np.isfinite(res),x0,np.nan); cz=[(_c:=memoria(x0[c]-np.nanmean(x0[c][:672]) if np.isfinite(x0[c][:672]).any() else x0[c],k,meia,kappa=.5,ka=1.)[0]) for c in range(nc)]; m0=np.array([np.nanmean(x0[c][:672]) if np.isfinite(x0[c][:672]).any() else 0. for c in range(nc)]); ad('dev_'+kk,x-(np.stack(cz)+m0[:,None]))
        ad('dp24',P['pres']-A.atras(P['pres'],24)); ad('rad_6h',A.media_nan([A.atras(P['rad'],j) for j in range(6)])); ad('cape',D['G_cape'][:,:,l,0]); ad('gfs_cloud',D['G_cloud'][:,:,l,0]); F.append(np.stack(f,-1))
    return np.stack(F,2),N,np.stack(AN,2),mu
