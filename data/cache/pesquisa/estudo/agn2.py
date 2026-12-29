"""Station-agnostic features on top of the hierarchical filter (kalman.py). The anchor is the filter's forecast; the trees only see weather that means the same everywhere,
how today differs from the last days, what the filter did and how wrong it has been lately. No city, latitude, longitude or elevation."""
import numpy as np,warnings; import arnes as A,agn,kalman as K
warnings.simplefilter('ignore')
def ancora(D,lat,lon,pr,meia=270.,lead0=False,inicio=None):
    """returns anchor[station,hour,lead], correction, state sd, noise sd, model mean. pr: one prior or a list with one per lead"""
    X,e,mu=K.regressores(D,lat,lon); nl=X.shape[2]; S=[K.filtra(X[:,:,l],e[:,:,l],pr[l] if isinstance(pr,list) else pr,24*(l+1),meia,inicio) for l in range(nl)]; c,s,r=(np.stack([z[i] for z in S],2) for i in range(3)); return mu+c,c,s,np.sqrt(r),mu
def atributos(D,lat,lon,pr,meia=270.,lead0=False,inicio=None):
    """X[station,hour,lead,k], names, anchor, mean. Same issue-time rule as agn.atributos."""
    T=D['T']; nc,n,nl,nm=T.shape; o=D['obs'][...,0]; so,es=A.sol(n,lat,lon); w=2*np.pi; AN,co,sd,rs,mu=ancora(D,lat,lon,pr,meia,lead0,inicio); r=np.radians(D['I_wd'][...,0]); u,v=-D['I_ws'][...,0]*np.sin(r),-D['I_ws'][...,0]*np.cos(r); gap=T[...,2]-D['I_dew'][...,0]; F=[]; N=[]; por=lambda f,x:np.stack([f(x[c]) for c in range(nc)])
    for l in range(nl):
        k=24*(l+1); f=[]; ad=lambda nome,x:(f.append(np.broadcast_to(np.asarray(x,np.float32),(nc,n))),N.append(nome) if l==0 else None); an=AN[:,:,l]; m=mu[:,:,l]
        ad('lead',0. if lead0 else l+1.); fc=T[:,:,l]+np.stack([por(lambda x:agn.memoria(x,k,12.)[0],o-T[:,:,l,q]) for q in range(nm)],-1); ad('std_c',np.nanstd(fc,-1)); ad('range_c',np.nanmax(fc,-1)-np.nanmin(fc,-1)); ad('models',np.isfinite(T[:,:,l]).sum(-1))
        for q in range(nm): ad('dc_'+A.M7[q],fc[:,:,q]-an)
        ad('k_corr',co[:,:,l]); ad('k_sd',sd[:,:,l]); ad('k_ruido',rs[:,:,l]); ad('raw_an',an-m)
        res=o-an
        for q,hl in(('3',3.),('12',12.),('40',40.)):
            z=[agn.memoria(res[c],k,hl) for c in range(nc)]; ad('mem_h'+q,np.stack([a for a,_,_ in z])); ad('mem_all'+q,np.stack([b for _,_,b in z]))
            if q=='12': ad('n_mem',np.stack([b for _,b,_ in z]))
        ad('err_size',por(lambda x:agn.memoria(np.abs(x),k,20.)[0],res)); ad('err_day',A.media_nan([A.atras(res,k+j) for j in range(24)],8))
        for a,x in(('hour_sin',np.sin(so*w/24)),('hour_cos',np.cos(so*w/24)),('hour_sin2',np.sin(so*w/12)),('hour_cos2',np.cos(so*w/12)),('season_sin',np.sin(es*w)),('season_cos',np.cos(es*w)),('solar_hour',so)): ad(a,x)
        ad('temp',an); ad('dt24',m-A.atras(m,24)); ad('dt3',m-A.atras(m,3)); P={kk:D[vv][:,:,l,0] for kk,vv in agn.FIS.items()}; P.update(gap=gap[:,:,l],u=u[:,:,l],v=v[:,:,l]); [ad(kk,x) for kk,x in P.items()]
        for kk in(*P,'t'): x=m if kk=='t' else P[kk]; ad('dev_'+kk,x-A.media_nan([A.atras(x,24*j) for j in range(1,15)],3))
        ad('dp24',P['pres']-A.atras(P['pres'],24)); ad('rad_6h',A.media_nan([A.atras(P['rad'],j) for j in range(6)])); ad('cape',D['G_cape'][:,:,l,0]); ad('gfs_cloud',D['G_cloud'][:,:,l,0]); F.append(np.stack(f,-1))
    return np.stack(F,2),N,AN.astype(np.float32),mu
