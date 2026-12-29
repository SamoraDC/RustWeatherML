"""Series costuradas (data/): para cada hora, o valor da rodada mais nova. Uma matriz [ponto, hora] por modelo e variavel."""
import sys,os,time,multiprocessing as mp; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from om_s3 import *; from locais import *; from modelos import *; import datetime as dt
SAIDA=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','dados','series'+'_pool'*POOL); CEL=os.path.join(SAIDA,'..','celulas'+'_pool'*POOL)
ERA5=['temperature_2m','dew_point_2m','precipitation','pressure_msl','cloud_cover','cloud_cover_low','cloud_cover_mid','cloud_cover_high','wind_u_component_10m','wind_v_component_10m','wind_gusts_10m','shortwave_radiation','direct_radiation','boundary_layer_height','total_column_integrated_water_vapour','soil_moisture_0_to_7cm','soil_moisture_7_to_28cm','soil_temperature_0_to_7cm','sea_surface_temperature']
EXTRA={'copernicus_era5':ERA5,'copernicus_era5_land':['temperature_2m','dew_point_2m','soil_moisture_0_to_7cm','soil_moisture_7_to_28cm','soil_temperature_0_to_7cm'],
'ecmwf_ifs_analysis_long_window':['temperature_2m','dew_point_2m','precipitation','pressure_msl','cloud_cover','wind_u_component_10m','wind_v_component_10m','total_column_integrated_water_vapour','soil_moisture_0_to_7cm'],
'cams_global':['aerosol_optical_depth','pm2_5','pm10','dust','ozone','carbon_monoxide'],'meteofrance_sea_surface_temperature':['sea_surface_temperature'],
'bom_access_global':[*BASE,'cloud_cover',*SD,'wind_gusts_10m','shortwave_radiation'],'kma_gdps':[*BASE,'cloud_cover',*UV,*SD,'wind_gusts_10m'],'ncep_gfs_graphcast025':['temperature_2m','precipitation','pressure_msl',*UV,'temperature_850hPa','geopotential_height_500hPa'],'cmc_gem_gdps':[*BASE,'cloud_cover',*UV,*SD,'wind_gusts_10m','shortwave_radiation'],
'ncep_aigefs025_ensemble_mean':GLOBAIS['ncep_aigefs025_ensemble_mean']}
def variaveis(m): return POOLVARS[m] if POOL else EXTRA[m] if m in EXTRA else REGIONAIS[m][0] if m in REGIONAIS else GLOBAIS[m]
def pontos(m): return TODOS if POOL else [TODOS[IDX[n]] for n in REGIONAIS[m][1]] if m in REGIONAIS else TODOS
def ts(ano): return int((dt.datetime(ano,1,1)-dt.datetime(1970,1,1)).total_seconds())
async def prepara(modelos):
    fs=await FS(200).abre(); T=[]; os.makedirs(CEL,exist_ok=True)
    async def m1(m):
        tem=set((await fs.lista(f'data/{m}/'))[0]); V=[v for v in variaveis(m) if v in tem]; F={}
        for v,(_,A) in zip(V,await asyncio.gather(*[fs.lista(f'data/{m}/{v}/') for v in V])): F[v]=[(n,sz) for n,sz,_ in A if re.match(r'(chunk_\d+|year_\d+)\.om$',n)]
        g=await Grade(m).carrega(fs); dts=g.meta['temporal_resolution_seconds']; cl=g.meta.get('chunk_time_length'); c=f'{CEL}/{m}.json'; P=pontos(m)
        if not os.path.exists(c):
            v0=V[0]; n0=max(F[v0],key=lambda x:x[0])[0]; r=await omfiles.OmFileReaderAsync.from_fsspec(fs,f'data/{m}/{v0}/{n0}'); L=await asyncio.gather(*[g.celula(r.shape,la,lo,el) for _,la,lo,el in P])
            json.dump({'shape':list(r.shape),'tipo':g.tipo,'pontos':[p[0] for p in P],'cel':[None if x is None else [list(map(int,x[0])),x[1],x[2],x[3]] for x in L]},open(c,'w'))
        cel=json.load(open(c)); tot=0
        for v in V:
            if os.path.exists(f'{SAIDA}/{m}/{v}.npy'): continue
            blocos=[]
            for n,sz in F[v]:
                k=int(re.search(r'\d+',n)[0]); a=ts(k) if n.startswith('year') else k*cl*dts; b=ts(k+1) if n.startswith('year') else a+cl*dts; blocos.append((n,sz,a,b))
            if POOL: blocos=[b for b in blocos if b[3]>1706313600]  # so desde 27/01/2024
            if not blocos: continue
            T.append((m,v,blocos,min(b[2] for b in blocos),max(b[3] for b in blocos),dts,[c and c[0] for c in cel['cel']],cel['shape'][1])); tot+=len(blocos)
        print(f'{m:34}{len(V)} variaveis, {tot} arquivos, passo {dts//3600} h, {len(cel["cel"])} pontos',flush=True)
    for x in await asyncio.gather(*[m1(m) for m in modelos],return_exceptions=True):
        if isinstance(x,Exception): print('ERRO preparo',type(x).__name__,x,flush=True)
    await fs.fecha(); return T
async def trabalha(T,conc,k,q):
    fs=await FS(conc).abre(); t=time.time(); feito=0
    async def uma(m,v,blocos,a0,b0,dts,cel,nx):
        out=np.full((len(cel),(b0-a0)//dts),np.nan,np.float32)
        async def bloco(n,sz,a,b):
            p=f'data/{m}/{v}/{n}'; fs.tam[p]=sz
            try: r=await omfiles.OmFileReaderAsync.from_fsspec(fs,p)
            except RuntimeError as e: print('arquivo invalido na origem',m,v,n,sz,str(e)[:60],flush=True); return
            L=r.shape[-1]; i=(a-a0)//dts
            async def ponto(j,c):
                if c is None: return
                x=np.ravel(await r.read_array((*c,slice(0,L)) if len(r.shape)==3 else (c[0]*nx+c[1],slice(0,L)))); alvo=out[j,i:i+L]; x=x[:len(alvo)]; ok=np.isfinite(x); alvo[:len(x)][ok]=x[ok]
            await asyncio.gather(*[ponto(j,c) for j,c in enumerate(cel)])
        # anos fechados primeiro, pedacos moveis depois (valem os moveis)
        for tipo in ('year','chunk'):
            B=[x for x in blocos if x[0].startswith(tipo)]
            for z in range(0,len(B),24): await asyncio.gather(*[bloco(*x) for x in B[z:z+24]])
        os.makedirs(f'{SAIDA}/{m}',exist_ok=True); f=f'{SAIDA}/{m}/{v}'; np.save(f+'.tmp.npy',out); json.dump(dict(t0=a0,passo=dts),open(f+'.json','w')); os.replace(f+'.tmp.npy',f+'.npy')
    for x in T:
        try: await uma(*x); feito+=1
        except Exception as e: print('ERRO',x[0],x[1],type(e).__name__,str(e)[:160],flush=True)
        if k==0: print(f'  proc0: {feito}/{len(T)} series, {fs.n/(time.time()-t):.0f} ped/s, {fs.falhas} falhas',flush=True)
    q.put((feito,fs.n,fs.b,fs.falhas)); await fs.fecha()
def proc(T,conc,k,q): asyncio.run(trabalha(T,conc,k,q))
if __name__=='__main__':
    M=sys.argv[1].split(','); P,C=int(sys.argv[2]),int(sys.argv[3]); T=asyncio.run(prepara(M)); T.sort(key=lambda x:-len(x[2])); print(len(T),'series,',sum(len(x[2]) for x in T),'arquivos',flush=True); t=time.time(); q=mp.Queue()
    ps=[mp.Process(target=proc,args=(T[k::P],C,k,q)) for k in range(P)]; [p.start() for p in ps]; R=[q.get() for _ in ps]; [p.join() for p in ps]
    print(f'feito {sum(r[0] for r in R)} series, {sum(r[1] for r in R)} pedidos, {sum(r[2] for r in R)/1e6:.0f} MB, {sum(r[3] for r in R)} falhas, {time.time()-t:.0f}s',flush=True)
