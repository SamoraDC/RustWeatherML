"""Scores. 'dithered' = expected score when the report y is replaced by y+U, U uniform over its rounding cell (analytic, no random numbers)."""
from comum import *
CEL_ARR=np.array([1,1,1,1,5/9,5/9,1,1,.1,1,1,1,1,1.])    # width of the rounding cell of each station's report, C (US hourly values are whole F)
def pos(a,w):
    """E[(a-u)+], u~U(-w/2,w/2)"""
    return np.where(a<=-w/2,0.,np.where(a>=w/2,a,(a+w/2)**2/(2*w)))
def is_(y,lo,hi,al,w=None):
    if w is None: return A.intervalo(y,lo,hi,al)
    return (hi-lo)+2/al*(pos(lo-y,w)+pos(y-hi,w))
def cob(y,lo,hi,w=None):
    if w is None: return np.where(np.isfinite(y)&np.isfinite(lo),((y>=lo)&(y<=hi)).astype(np.float32),np.nan)
    return np.where(np.isfinite(y)&np.isfinite(lo),np.clip((np.minimum(hi,y+w/2)-np.maximum(lo,y-w/2))/w,0,1),np.nan)
def crps(y,q,w=None):
    """2*mean pinball over QS; y[...], q[...,19]"""
    if w is None: return A.pinball(y,q)
    w=np.asarray(w)[...,None] if np.ndim(w) else w; d=y[...,None]-q; return 2*np.mean(A.QS*pos(d,w)+(1-A.QS)*pos(-d,w),-1)
def porcidade(x,m=None):
    """mean over cities of the city means (equal weight)"""
    x=np.where(m,x,np.nan) if m is not None else x; return float(np.nanmean(np.nanmean(x.reshape(x.shape[0],-1),1)))
def estacao(n=17544):
    """0 winter 1 spring 2 summer 3 autumn, local"""
    es=A.sol(n,A.LAT,A.LON)[1]%1; doy=es*365.25; return np.select([(doy<60)|(doy>=335),(doy>=60)&(doy<152),(doy>=152)&(doy<244)],[0,1,2],3)
def resumo(q,y,F,med=None):
    """q[city,hour,lead,23] absolute quantiles; returns dict of losses and of a table of diagnostics"""
    lo,hi=q[...,I10],q[...,I90]; lo5,hi5=q[...,I025],q[...,I975]; L=dict(is80=is_(y,lo,hi,.2),is95=is_(y,lo5,hi5,.05),crps=crps(y,q[...,IQS])); W=np.broadcast_to(CEL_ARR[:,None,None],y.shape); L.update(is80_d=is_(y,lo,hi,.2,W),is95_d=is_(y,lo5,hi5,.05,W),crps_d=crps(y,q[...,IQS],W)); L['c80']=cob(y,lo,hi); L['c95']=cob(y,lo5,hi5); L['c80_d']=cob(y,lo,hi,W); L['c95_d']=cob(y,lo5,hi5,W); L['w80']=hi-lo; L['w95']=hi5-lo5; return L
def fatias(L,F,cel,est):
    """coverage of the 80 % band by width quintile (pooled and inside each city), season, solar block, hottest/coldest 5 % of forecasts, city, lead"""
    c=L['c80']; w=np.where(np.isfinite(c),L['w80'],np.nan); m=np.isfinite(c); D={}; e=np.nanquantile(w,[.2,.4,.6,.8]); k=np.digitize(np.nan_to_num(w),e); D['quintil']=[round(100*float(c[m&(k==i)].mean()),1) for i in range(5)]; D['largura_quintil']=[round(float(w[m&(k==i)].mean()),2) for i in range(5)]
    kc=np.stack([np.digitize(np.nan_to_num(w[i]),np.nanquantile(w[i],[.2,.4,.6,.8])) for i in range(w.shape[0])]); D['quintil_na_cidade']=[round(100*float(c[m&(kc==i)].mean()),1) for i in range(5)]
    c9=L['c95']; D['quintil95']=[round(100*float(c9[m&(k==i)].mean()),1) for i in range(5)]
    b=np.broadcast_to(cel[...,None],c.shape); D['bloco_hora']=[round(100*float(c[m&(b==i)].mean()),1) for i in range(8)]; s=np.broadcast_to(est[...,None],c.shape); D['estacao(inv,pri,ver,out)']=[round(100*float(c[m&(s==i)].mean()),1) for i in range(4)]
    hot=np.stack([np.stack([F[i,:,l]>=np.nanquantile(F[i,:,l],.95) for l in range(3)],1) for i in range(F.shape[0])]); cold=np.stack([np.stack([F[i,:,l]<=np.nanquantile(F[i,:,l],.05) for l in range(3)],1) for i in range(F.shape[0])]); D['quente5']=round(100*float(c[m&hot].mean()),1); D['frio5']=round(100*float(c[m&cold].mean()),1); D['quente5_95']=round(100*float(c9[m&hot].mean()),1); D['frio5_95']=round(100*float(c9[m&cold].mean()),1)
    D['cidade']={A.CID[i][:9]:round(100*float(np.nanmean(c[i])),1) for i in range(c.shape[0]) if m[i].any()}; D['antecedencia']=[round(100*float(np.nanmean(c[:,:,l])),1) for l in range(3)]; D['antecedencia95']=[round(100*float(np.nanmean(c9[:,:,l])),1) for l in range(3)]; return D
