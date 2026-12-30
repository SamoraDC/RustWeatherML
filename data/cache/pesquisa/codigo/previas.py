"""Previsoes com antecedencia fixa (previous-runs-api). Fila por prioridade, dentro da cota gratuita: 600/min, 5.000/h, 10.000/dia (UTC)."""
import urllib.request,urllib.error,json,os,sys,time,datetime as dt,threading,collections
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from locais import CIDADES
S=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','dados','previas'); os.makedirs(S,exist_ok=True)
FIM=dt.date(2026,12,23); INI=dt.date(2024,2,1); ANO2=dt.date(2024,12,25)
M7=['ecmwf_ifs025','gfs_seamless','icon_seamless','gem_seamless','jma_seamless','meteofrance_seamless','ecmwf_aifs025_single']; UK='ukmo_global_deterministic_10km'
BR=CIDADES[:4]
FILA=[ # nome, variaveis, modelos, dias, cidades, inicio
('vento',['wind_speed_10m','wind_direction_10m'],[m for m in M7 if m!='icon_seamless']+[UK],[1,2,3],CIDADES,ANO2),
('rajada',['wind_gusts_10m'],['ecmwf_ifs025','gfs_seamless','gem_seamless','meteofrance_seamless',UK],[1,2,3],CIDADES,ANO2),
('umidade',['relative_humidity_2m'],[m for m in M7],[1,2,3],CIDADES,ANO2),
('nuvem',['cloud_cover','shortwave_radiation'],['ecmwf_ifs025','gem_seamless','meteofrance_seamless','ecmwf_aifs025_single'],[1,2,3],BR,INI),
('fisica_ec',['total_column_integrated_water_vapour','cape','soil_moisture_0_to_7cm','cloud_cover_low','cloud_cover_mid','cloud_cover_high','pressure_msl'],['ecmwf_ifs025'],[1,2,3],BR,INI),
('fisica_gfs',['total_column_integrated_water_vapour','convective_inhibition','lifted_index','boundary_layer_height','cloud_cover_low','pressure_msl'],['gfs_seamless'],[1,2,3],BR,INI),
('longo_t',['temperature_2m'],['ecmwf_ifs025','gfs_seamless','icon_seamless','gem_seamless','jma_seamless','ecmwf_aifs025_single'],[4,5,6,7],CIDADES,INI),
('longo_p',['precipitation'],['ecmwf_ifs025','gfs_seamless','icon_seamless','gem_seamless','jma_seamless','ecmwf_aifs025_single'],[4,5,6,7],CIDADES,INI),
('longo_v',['wind_speed_10m','wind_direction_10m'],['ecmwf_ifs025','gfs_seamless','gem_seamless','ecmwf_aifs025_single'],[4,5,6,7],CIDADES,ANO2),
('vento_a',['wind_speed_10m','wind_direction_10m'],[m for m in M7 if m!='icon_seamless']+[UK],[1,2,3],CIDADES,(INI,ANO2)),
('rajada_a',['wind_gusts_10m'],['ecmwf_ifs025','gfs_seamless','gem_seamless','meteofrance_seamless',UK],[1,2,3],CIDADES,(INI,ANO2)),
('umidade_a',['relative_humidity_2m'],[m for m in M7],[1,2,3],CIDADES,(INI,ANO2)),
('pressao',['pressure_msl'],[m for m in M7],[1,2,3],CIDADES,INI),
('nuvem_m',['cloud_cover','shortwave_radiation'],['ecmwf_ifs025','gem_seamless','meteofrance_seamless','ecmwf_aifs025_single'],[1,2,3],CIDADES[4:],INI)]
ORD=[tuple(p[:4]) for p in json.load(open(os.path.join(S,'..','pool','ordem.json')))] if os.path.exists(os.path.join(S,'..','pool','ordem.json')) else []  # POOL_T
A8=(dt.date(2024,8,1),dt.date(2025,8,1)); ICON=['dew_point_2m','cloud_cover','wind_speed_10m','wind_direction_10m','wind_gusts_10m','pressure_msl','shortwave_radiation']
for i in range(0,len(ORD),4):  # lotes de 4 estacoes: temperatura de 7 modelos + fisica do ICON, juntas
    FILA+=[(f'pool_t',['temperature_2m'],M7,[1,2,3],ORD[i:i+4],A8),(f'pool_f',ICON,['icon_seamless'],[1,2,3],ORD[i:i+4],A8)]
gasto=collections.deque(); trava=threading.Lock(); esgotou=[0.0]; tempos=collections.deque(maxlen=60)
def espera(p):
    while True:
        with trava:
            t=time.time()
            while gasto and t-gasto[0][0]>3600: gasto.popleft()
            m=sum(w for a,w in gasto if t-a<60); h=sum(w for _,w in gasto)
            if t>=esgotou[0] and m+p<=520 and h+p<=4700: gasto.append((t,p)); return
        time.sleep(2)
def um(a):
    nome,vs,ms,ls,c,a0,b0=a; f=f'{S}/{nome}/{c[0]}_{a0}_{b0}.json'
    if os.path.exists(f): return 0
    cols=[f'{v}_previous_day{l}' for v in vs for l in ls]; dias=(b0-a0).days+1; peso=max(1,len(cols)*len(ms)/10)*max(1,dias/14)
    u=f'https://previous-runs-api.open-meteo.com/v1/forecast?latitude={c[1]}&longitude={c[2]}&elevation={c[3]:g}&hourly={",".join(cols)}&models={",".join(ms)}&timezone=GMT&start_date={a0}&end_date={b0}&wind_speed_unit=ms'
    for t in range(40):
        espera(peso); t0=time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'weather-research-client/1.0'}),timeout=420) as r: b=r.read()
            j=json.loads(b); assert 'hourly' in j; os.makedirs(os.path.dirname(f),exist_ok=True); open(f+'.tmp','wb').write(b); os.replace(f+'.tmp',f); tempos.append(time.time()-t0); return peso
        except urllib.error.HTTPError as e:
            x=e.read()[:300].decode('utf8','replace')
            if e.code==429 and 'aily' in x:
                n=dt.datetime.now(dt.timezone.utc); m=(n+dt.timedelta(days=1)).replace(hour=0,minute=4,second=0); esgotou[0]=time.time()+(m-n).total_seconds(); print(f'cota diaria acabou {n:%H:%M}; retomo {m:%d/%m %H:%M} UTC',flush=True)
            elif e.code==429: esgotou[0]=time.time()+(3600 if 'our' in x else 65); print('429',x[:120],flush=True)
            else: print(nome,c[0],a0,e.code,x[:200],flush=True); time.sleep(10); 
            if e.code==400: return -1
        except Exception as e: print(nome,c[0],a0,type(e).__name__,str(e)[:80],flush=True); time.sleep(5+5*t)
    return -1
if __name__=='__main__':
    quais=sys.argv[1].split(',') if len(sys.argv)>1 else None; usado=0
    for nome,vs,ms,ls,cs,ini in (sorted((f for f in FILA if f[0] in quais),key=lambda f:min(quais.index(q) for q in quais if q==f[0] or (q=='pool_t' and f[0]=='pool_f'))) if quais else FILA):
        a,b=ini if isinstance(ini,tuple) else (ini,FIM+dt.timedelta(1)); J=[]; d=a
        while d<b: e=min(b,d+dt.timedelta(56)); J.append((d,e-dt.timedelta(1))); d=e
        T=[(nome,vs,ms,ls,c,x,y) for c in cs for x,y in J[::-1]]
        with ThreadPoolExecutor(3) as ex: R=list(ex.map(um,T))
        usado+=sum(r for r in R if r>0); print(f'{dt.datetime.now(dt.timezone.utc):%d %H:%M} {nome}: {len(T)} pedidos, {sum(r<0 for r in R)} falhas, gasto acumulado {usado:.0f}, mediana {sorted(tempos)[len(tempos)//2] if tempos else 0:.0f} s por pedido',flush=True)
