"""Series de prazo curto (0-6 h) alinhadas por hora + observacoes de todos os pontos. zero(ini,fim,destino,pool)"""
import json,os,sys,datetime as dt,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import monta as M
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
R=M.R
EST37=M.EST+['SBGR','SBMT','SBGL','SBJR','SBTA','A701','A771','SBCT','SBPA','SBFL','SBCF','SBBR','SBSV','SBRF','SBEG','ORD','LEMD','LFPG','YSSY','FAOR','VIDP','SAEZ','RKSI']
MOD=['ecmwf_ifs025','ncep_gfs013','dwd_icon','cmc_gem_gdps','jma_gsm','meteofrance_arpege_world025','ecmwf_aifs025_single']  # mesma ordem dos 7 modelos
TROCA={'dwd_icon':'dwd_icon_global_native','cmc_gem_gdps':'cmc_gem_gdps_15km'}  # sucessores, completam o que falta
VAR={'T':'temperature_2m','RH':'relative_humidity_2m','P':'precipitation','PR':'pressure_msl','C':'cloud_cover','G':'wind_gusts_10m'}
EXTRA=[('ecmwf_ifs025',v) for v in('total_column_integrated_water_vapour','cape','soil_moisture_0_to_7cm','cloud_cover_low','cloud_cover_mid','cloud_cover_high','temperature_850hPa','relative_humidity_850hPa','relative_humidity_700hPa','temperature_500hPa','geopotential_height_500hPa','wind_u_component_850hPa','wind_v_component_850hPa','vertical_velocity_700hPa','shortwave_radiation')]+[('ncep_gfs013',v) for v in('boundary_layer_height','total_column_integrated_water_vapour','cloud_cover_low','soil_moisture_0_to_10cm','shortwave_radiation','sensible_heat_flux','latent_heat_flux')]+[('ncep_gfs025',v) for v in('cape','convective_inhibition','lifted_index','temperature_850hPa','relative_humidity_700hPa')]+[('dwd_icon',v) for v in('cape','cloud_cover_low','cloud_cover_mid','cloud_cover_high','direct_radiation','diffuse_radiation','temperature_850hPa','soil_moisture_0_to_1cm')]+[('cams_global','aerosol_optical_depth'),('cams_global','pm2_5'),('meteofrance_sea_surface_temperature','sea_surface_temperature')]
def dist(a,b,c,d):
    a,b,c,d=map(np.radians,(a,b,c,d)); return 6371*2*np.arcsin(np.sqrt(np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2))
def hermite(y,p):
    """[ponto,k] a cada p horas -> hora em hora (Catmull-Rom); NaN se faltar um dos extremos"""
    a,b=y[:,:-1],y[:,1:]; pr=np.concatenate([y[:,:1],y[:,:-2]],1) if y.shape[1]>2 else a; nx=np.concatenate([y[:,2:],y[:,-1:]],1) if y.shape[1]>2 else b
    pr=np.where(np.isfinite(pr),pr,a); nx=np.where(np.isfinite(nx),nx,b); out=np.empty((y.shape[0],a.shape[1]*p),np.float32)
    for j in range(p): x=j/p; out[:,j::p]=a+x*(b-pr)/2+x*x*(pr-2.5*a+2*b-nx/2)+x**3*(1.5*a-1.5*b+(nx-pr)/2)
    return np.concatenate([out,y[:,-1:]],1)
def serie(pasta,m,v,i0,n,suave=True):
    f=f'{R}/{pasta}/{m}/{v}'
    if not os.path.exists(f+'.npy'): return None
    j=json.load(open(f+'.json')); p=j['passo']//3600; t0=j['t0']//3600; x=np.load(f+'.npy',mmap_mode='r'); a=max(0,(i0-t0)//p-2); b=min(x.shape[1],(i0+n-t0)//p+3)
    if b<=a+3: return None
    y=np.array(x[:,a:b],np.float32); h=t0+a*p
    if p>1:
        if v=='precipitation' or 'radiation' in v:  # acumulados/medias do periodo anterior: repete (chuva dividida por hora)
            y=np.repeat(y/(p if v=='precipitation' else 1),p,1); h=h-p+1
        else: y=hermite(y,p) if suave else np.where(np.arange(y.shape[1]*p)%p==0,np.repeat(y,p,1),np.nan)
    o=np.full((x.shape[0],n),np.nan,np.float32); s=h-i0; c,d=max(0,s),min(n,s+y.shape[1]); 
    if d>c: o[:,c:d]=y[:,c-s:d-s]
    return o
def inmet(cod,i0,n,alt):
    o=np.full((n,10),np.nan,np.float32); f=f'{R}/inmet/{cod}.npz'
    if not os.path.exists(f): return o
    z=np.load(f); x=z['x']; s=int(z['t0'])-i0; a,b=max(0,s),min(n,s+len(x)); 
    if b<=a: return o
    y=x[a-s:b-s]; T=y[:,5]; Td=y[:,6]; o[a:b,0]=T; o[a:b,1]=Td; ws=y[:,16]; o[a:b,2]=ws; o[a:b,3]=np.where(ws==0,np.nan,y[:,14]); o[a:b,4]=y[:,15]; o[a:b,5]=y[:,1]*np.exp(9.80665*alt/(287.05*(np.where(np.isfinite(T),T,20)+273.15+0.00325*alt))); o[a:b,8]=y[:,0]; o[a:b,6]=np.where(np.isfinite(y[:,0]),y[:,0]>0,np.nan); return o
def um_ponto(a):
    e,i0,n,anos,alt,pasta=a
    if e is None: return M.limpa(M.meteostat(i0,n,anos))
    return M.limpa(inmet(e,i0,n,alt) if len(e)==4 and e[0] in 'ASFBG' and e[1:].isdigit() else M.metar(e,i0,n,anos))
def zero(ini,fim,destino,pool=False):
    i0,n=M.H0(ini),M.H0(fim)+24-M.H0(ini); os.makedirs(destino,exist_ok=True); suf='_pool'*pool
    if pool: P=[tuple(p) for p in json.load(open(R+'/pool/pool.json'))]; est=[p[0][1:] if p[0][0]=='K' and p[4]=='metar' else p[0] for p in P]
    else:
        import locais; P=locais.TODOS; est=EST37
    el=np.array([p[3] for p in P]); la=np.array([p[1] for p in P]); lo=np.array([p[2] for p in P]); A={}
    def corr(m,v,x):
        if x is None: return None
        if v=='temperature_2m':
            c=json.load(open(f'{R}/celulas{suf}/{m}.json'))['cel']; h=np.array([np.nan if k is None or k[3] is None or k[3]<-900 else k[3] for k in c]); x=x+(np.where(np.isfinite(h),h,el)-el)[:,None]*.0065
        return x.astype(np.float32)
    def junta(m,v):
        x=corr(m,v,serie('series'+suf,m,v,i0,n)); s=TROCA.get(m)
        if s: y=corr(s,v,serie('series'+suf,s,v,i0,n)); x=y if x is None else x if y is None else np.where(np.isfinite(x),x,y)
        return np.full((len(P),n),np.nan,np.float32) if x is None else x
    with ThreadPoolExecutor(8) as ex:
        for k,v in VAR.items(): A['Z_'+k]=np.stack(list(ex.map(lambda m:junta('ncep_gfs025' if m=='ncep_gfs013' and v in('pressure_msl','wind_gusts_10m') else m,v),MOD)),-1)
        def uv(m):
            u,v=junta(m,'wind_u_component_10m'),junta(m,'wind_v_component_10m'); s=TROCA.get(m,m)
            if m=='cmc_gem_gdps':
                w,d=junta(m,'wind_speed_10m'),junta(m,'wind_direction_10m')  # old 25 km and new 15 km feeds both publish speed and direction, not u and v
                if w is not None and d is not None: r=np.radians(d); u=np.where(np.isfinite(u),u,-w*np.sin(r)); v=np.where(np.isfinite(v),v,-w*np.cos(r))
            return u,v
        q=list(ex.map(uv,MOD)); A['Z_U']=np.stack([a for a,_ in q],-1).astype(np.float32); A['Z_V']=np.stack([b for _,b in q],-1).astype(np.float32); nomes=[]
        if not pool:
            z=list(ex.map(lambda a:serie('series',a[0],a[1],i0,n),EXTRA)); nomes=[f'{a}/{b}' for (a,b),x in zip(EXTRA,z) if x is not None]; A['Z_X']=np.stack([x for x in z if x is not None],-1)
    if pool:  # radiacao do ICON (direta + difusa) e CAPE do GFS; observacoes vem de monta_pool.py
        sr=[serie('series_pool','dwd_icon',v,i0,n) for v in('direct_radiation','diffuse_radiation')]; A['Z_SR']=(sr[0]+sr[1])[...,None] if all(x is not None for x in sr) else np.full((len(P),n,1),np.nan,np.float32); c=serie('series_pool','ncep_gfs025','cape',i0,n); A['Z_CAPE']=(c if c is not None else np.full((len(P),n),np.nan,np.float32))[...,None]; O=None
    else:
        with ProcessPoolExecutor(8) as ex: O=np.stack(list(ex.map(um_ponto,[(e,i0,n,range(ini.year,fim.year+1),el[i],None) for i,e in enumerate(est)],chunksize=4)))
        np.save(f'{destino}/OBS_todos.npy',O)
    for k,x in A.items(): np.save(f'{destino}/{k}.npy',x)
    json.dump(dict(pontos=[p[0] for p in P],estacao=est,lat=la.tolist(),lon=lo.tolist(),elev=el.tolist(),modelos=MOD,extras=nomes),open(f'{destino}/pontos.json','w'))
    if not pool:  # vizinhos do INMET ate 250 km das 4 cidades brasileiras
        e=json.load(open(R+'/inmet/estacoes.json'))['estacoes']; V=[(c,m['lat'],m['lon'],m['alt']) for c,m in e.items() if all(np.isfinite([m['lat'],m['lon'],m['alt']])) and dist(m['lat'],m['lon'],la[:4],lo[:4]).min()<250]
        with ProcessPoolExecutor(8) as ex: W=np.stack(list(ex.map(um_ponto,[(c,i0,n,[],a,None) for c,_,_,a in V],chunksize=8)))
        ok=np.isfinite(W[:,:,0]).mean(1)>.3; np.save(f'{destino}/OBS_vizinhos.npy',W[ok]); json.dump([dict(cod=v[0],lat=v[1],lon=v[2],alt=v[3]) for v,o in zip(V,ok) if o],open(f'{destino}/vizinhos.json','w'))
    return A,O
if __name__=='__main__':
    A,O=zero(dt.date(2024,2,1),dt.date(2026,1,31),R+'/explora'); print({k:(x.shape,round(100*float(np.isfinite(x).mean()),1)) for k,x in A.items()}); e=A['Z_T']-O[:,:,None,0]; print('MAE dia 0 por modelo',np.nanmean(np.abs(e),(0,1)).round(2)); print('por modelo, cidades',np.nanmean(np.abs(e[:14]),(0,1)).round(2)); mm=np.nanmean(A['Z_T'],-1)-O[...,0]; print('media dos modelos por ponto',dict(zip(json.load(open(R+'/explora/pontos.json'))['pontos'],np.nanmean(np.abs(mm),1).round(2))))
    print('vizinhos',np.load(R+'/explora/OBS_vizinhos.npy').shape)
