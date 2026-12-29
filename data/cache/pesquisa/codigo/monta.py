"""Tabela horaria alinhada das 14 cidades. monta(ini,fim,destino): o arquivo de desenvolvimento termina em 2026-09-21 23 UTC; o cofre so e montado no fim."""
import json,glob,os,sys,re,gzip,datetime as dt,numpy as np,polars as pl
from concurrent.futures import ProcessPoolExecutor
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','dados'); C=os.path.join(R,'..','..')
CID=['sao_paulo','rio_de_janeiro','sao_jose_dos_campos','campinas','new_york','los_angeles','london','berlin','oslo','tokyo','shanghai','chongqing','nanjing','dubai']
EST=['SBSP','SBRJ','SBSJ','SBKP','NYC','LAX','EGLC','EDDB',None,'RJTT','ZSSS','ZUCK','ZSNJ','OMDB']
M7=['ecmwf_ifs025','gfs_seamless','icon_seamless','gem_seamless','jma_seamless','meteofrance_seamless','ecmwf_aifs025_single']; UK='ukmo_global_deterministic_10km'
H0=lambda d:int((dt.datetime(d.year,d.month,d.day)-dt.datetime(1970,1,1)).total_seconds()//3600)
G={ # nome: (pasta, prefixo do arquivo, variavel, modelos, leads)
'T':('v3','temp','temperature_2m',M7,(1,2,3)),'P':('v3','precip','precipitation',M7,(1,2,3)),
**{f'I_{k}':('v3','icon',v,None,(1,2,3)) for k,v in dict(dew='dew_point_2m',cloud='cloud_cover',ws='wind_speed_10m',wd='wind_direction_10m',gust='wind_gusts_10m',pres='pressure_msl',rad='shortwave_radiation').items()},
**{f'G_{k}':('v3','gfs',v,None,(1,2,3)) for k,v in dict(cape='cape',cloud='cloud_cover',dew='dew_point_2m').items()},
'WS':('previas','vento*','wind_speed_10m',M7+[UK],(1,2,3)),'WD':('previas','vento*','wind_direction_10m',M7+[UK],(1,2,3)),'WG':('previas','rajada*','wind_gusts_10m',M7+[UK],(1,2,3)),
'RH':('previas','umidade*','relative_humidity_2m',M7,(1,2,3)),'CC':('previas','nuvem*','cloud_cover',M7,(1,2,3)),'SR':('previas','nuvem*','shortwave_radiation',M7,(1,2,3)),
'TL':('previas','longo_t','temperature_2m',M7,(4,5,6,7)),'PL':('previas','longo_p','precipitation',M7,(4,5,6,7))}
def le(a):
    f,itens,i0,n=a; j=json.load(open(f))['hourly']; t=[H0(dt.date.fromisoformat(j['time'][0][:10]))+int(j['time'][0][11:13])-i0,len(j['time'])]; out=[]
    for nome,v,ms,ls in itens:
        for l,L in enumerate(ls):
            for m,mm in enumerate(ms or [None]):
                k=f'{v}_previous_day{L}'+(f'_{mm}' if mm else '')
                if k in j: out.append((nome,l,m,np.array([np.nan if x is None else x for x in j[k]],np.float32)))
    return f,t,out
def previsoes(i0,n):
    A={k:np.full((14,n,len(g[4]),len(g[3] or [0])),np.nan,np.float32) for k,g in G.items()}; T={}
    for k,(p,pre,v,ms,ls) in G.items():
        for c,cid in enumerate(CID):
            fs=glob.glob(f'{C}/nwp/{pre}_{cid}_*.json') if p=='v3' else glob.glob(f'{R}/previas/{pre}/{cid}_*.json')
            for f in fs:
                a,b=re.findall(r'\d{4}-\d\d-\d\d',f)[-2:]
                if H0(dt.date.fromisoformat(a))<i0+n and H0(dt.date.fromisoformat(b))+24>i0: T.setdefault((f,c),[]).append((k,v,ms,ls))
    with ProcessPoolExecutor(12) as ex:
        for (f,c),(_,(o,tam),out) in zip(T,ex.map(le,[(f,it,i0,n) for (f,c),it in T.items()],chunksize=16)):
            a,b=max(0,o),min(n,o+tam)
            for nome,l,m,x in out: A[nome][c,a:b,l,m]=x[a-o:b-o]
    for k in('I_ws','I_gust'): A[k]/=3.6  # km/h no cache da v3; aqui tudo em m/s
    return A
OBS=['temp','dew','ws','wd','gust','pres','rain','thunder','amount','cloud']
def metar(est,i0,n,anos,pasta='metar'):
    o=np.full((n,len(OBS)),np.nan,np.float32); fs=[f'{R}/{pasta}/{est}_{a}.csv.gz' for a in anos if os.path.exists(f'{R}/{pasta}/{est}_{a}.csv.gz')]
    if not fs: return o
    d=pl.concat([pl.read_csv(gzip.open(f).read(),infer_schema=False,columns=['valid','tmpf','dwpf','drct','sknt','p01i','alti','mslp','gust','skyc1','skyc2','skyc3','skyc4','wxcodes','metar']) for f in fs])
    d=d.with_columns(pl.col('valid').str.to_datetime('%Y-%m-%d %H:%M',strict=False).dt.epoch('s').floordiv(60).alias('m'),*[pl.col(k).cast(pl.Float64,strict=False) for k in('tmpf','dwpf','drct','sknt','p01i','alti','mslp','gust')]).drop_nulls('m').sort('m')
    # decimos do grupo T dos EUA: T00441044
    tg=d['metar'].fill_null('').str.extract(r'\sT([01]\d{3}[01]\d{3})(?:\s|$)'); dec=lambda a:(pl.when(tg.str.slice(a,1)=='1').then(-1.).otherwise(1.)*tg.str.slice(a+1,3).cast(pl.Float64,strict=False)/10)
    q=d.with_columns(dec(0).alias('tt'),dec(4).alias('td')); m=q['m'].to_numpy(); ne=(m+30)//60-i0; gap=np.abs(m-(ne+i0)*60)
    f=lambda k:q[k].cast(pl.Float64).fill_null(float('nan')).to_numpy()
    tc=np.where(np.isfinite(f('tt')),f('tt'),np.round((f('tmpf')-32)/1.8,1)); td=np.where(np.isfinite(f('td')),f('td'),np.round((f('dwpf')-32)/1.8,1))
    # paises com grau inteiro: o Fahrenheit do IEM volta ao inteiro exato
    wd=np.where(f('sknt')==0,np.nan,f('drct')); cob=np.full(len(m),np.nan)
    for k in('skyc1','skyc2','skyc3','skyc4'):
        s=q[k].fill_null('').to_numpy(); v=np.select([np.isin(s,['CLR','SKC','NSC','NCD','CAVOK']),s=='FEW',s=='SCT',s=='BKN',np.isin(s,['OVC','VV'])],[0,.19,.44,.75,1.],np.nan); cob=np.fmax(cob,v)
    cav=q['metar'].fill_null('').str.contains(r'CAVOK|NSC|NCD|CLR|SKC').to_numpy(); cob=np.where(np.isnan(cob)&cav,0,cob)
    V={'temp':tc,'dew':td,'ws':f('sknt')*.514444,'wd':wd,'pres':np.where(np.isfinite(f('mslp')),f('mslp'),f('alti')*33.8639),'cloud':cob}
    ok=(ne>=0)&(ne<n)&(gap<=20)
    for k,x in V.items():
        s=ok&np.isfinite(x)&np.isfinite(tc if k!='wd' else x); ii=np.flatnonzero(s); ii=ii[np.lexsort((-ii,-gap[ii]))]; o[ne[ii],OBS.index(k)]=x[ii]  # o de menor distancia grava por ultimo
    hb=(m+59)//60-i0; s=(hb>=0)&(hb<n); wx=q['wxcodes'].fill_null('').to_numpy(); pre=np.array([bool(re.search(r'(DZ|RA|SN|SG|PL|GR|GS|IC|UP)',w)) and not all(re.match(r'^(VC|\+?FC)',z) for z in w.split()) for w in wx]); p1=np.nan_to_num(f('p01i'))*25.4
    ch=(pre|(p1>0)).astype(np.float32); tr=np.array(['TS' in w for w in wx],np.float32)
    for k,x in(('rain',ch),('thunder',tr),('gust',f('gust')*.514444),('amount',p1 if est in('NYC','LAX') or pasta=='metar_us' else np.full(len(m),np.nan))):
        y=np.full(n,np.nan,np.float32); z=s&np.isfinite(x); np.fmax.at(y,hb[z],x[z].astype(np.float32)); o[:,OBS.index(k)]=y
    return o
def meteostat(i0,n,anos):
    o=np.full((n,len(OBS)),np.nan,np.float32)
    for f in sorted(glob.glob(f'{C}/meteostat/*01492*'))+sorted(glob.glob(f'{C}/meteostat/*.csv.gz')):
        b=open(f,'rb').read(); b=gzip.decompress(b) if b[:2]==b'\x1f\x8b' else b
        d=pl.read_csv(b,infer_schema=False)
        if 'temp' not in d.columns: continue
        hh=np.array([H0(dt.date(int(a),int(m),int(x)))+int(h) for a,m,x,h in zip(d['year'],d['month'],d['day'],d['hour'])])-i0; s=(hh>=0)&(hh<n)
        for k,v,e in(('temp','temp',1.),('ws','wspd',1/3.6),('wd','wdir',1.),('gust','wpgt',1/3.6),('pres','pres',1.),('amount','prcp',1.)):
            if v not in d.columns: continue
            x=d[v].cast(pl.Float64,strict=False).fill_null(float('nan')).to_numpy()*e; src=d[v+'_source'].fill_null('').to_numpy() if v+'_source' in d.columns else np.array(['?']*len(x)); x=np.where(np.isin(src,['','dwd_mosmix'])|((v=='prcp')&(src=='ghcnh')),np.nan,x); o[hh[s],OBS.index(k)]=x[s]
    a=o[:,OBS.index('amount')]; o[:,OBS.index('rain')]=np.where(np.isnan(a),np.nan,a>0); return o
def limpa(o):
    t=o[:,0]; u=None
    for i in np.flatnonzero(np.isfinite(t)):
        if u is not None and i-u==1 and abs(t[i]-t[u])>15: o[i,:2]=np.nan
        else: u=i
    return o
def um_obs(a):
    c,i0,n,anos=a; return limpa(meteostat(i0,n,anos) if EST[c] is None else metar(EST[c],i0,n,anos))
def monta(ini,fim,destino):
    i0,n=H0(ini),H0(fim)+24-H0(ini); os.makedirs(destino,exist_ok=True); A=previsoes(i0,n)
    with ProcessPoolExecutor(8) as ex: O=np.stack(list(ex.map(um_obs,[(c,i0,n,range(ini.year,fim.year+1)) for c in range(14)])))
    for k,x in A.items(): np.save(f'{destino}/{k}.npy',x)
    np.save(f'{destino}/obs.npy',O); json.dump(dict(i0=i0,n=n,cidades=CID,obs=OBS,modelos=M7+[UK],inicio=str(ini),fim=str(fim)),open(f'{destino}/meta.json','w')); return A,O
if __name__=='__main__':
    assert len(sys.argv)==1; A,O=monta(dt.date(2024,2,1),dt.date(2026,9,21),R+'/dev')
    print('horas',O.shape[1]); print('obs preenchidas (%) por cidade:'); 
    for c in range(14): print(f'{CID[c]:20}',*[f'{OBS[k]} {100*np.isfinite(O[c,:,k]).mean():.0f}' for k in range(len(OBS))])
    e=np.nanmean(A['T'],-1)-O[:,:,None,0]; print('MAE da media dos 7 modelos por lead',np.nanmean(np.abs(e),(0,1)).round(3),'Brasil',np.nanmean(np.abs(e[:4]),(0,1)).round(3)); print({k:round(100*float(np.isfinite(x).mean()),1) for k,x in A.items()})
