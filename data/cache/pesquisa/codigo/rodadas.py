"""Baixa rodada por rodada (data_run) nos pontos do estudo. Uso: rodadas.py <modelo,...> <processos> <conexoes por processo> [limite de rodadas]"""
import sys,os,time,multiprocessing as mp; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from om_s3 import *; from locais import *; from modelos import *
SAIDA=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','dados','rodadas'+'_pool'*POOL); CEL=os.path.join(SAIDA,'..','celulas'+'_pool'*POOL)
def pontos(m): return TODOS if POOL else [TODOS[IDX[n]] for n in REGIONAIS[m][1]] if m in REGIONAIS else TODOS
def variaveis(m): return POOLVARS[m] if POOL else REGIONAIS[m][0] if m in REGIONAIS else GLOBAIS[m]
async def celulas(fs,m,exemplo):
    c=f'{CEL}/{m}.json'
    if os.path.exists(c): return json.load(open(c))
    g=await Grade(m).carrega(fs); r=await omfiles.OmFileReaderAsync.from_fsspec(fs,exemplo); P=pontos(m)
    L=await asyncio.gather(*[g.celula(r.shape,la,lo,el) for _,la,lo,el in P]); d={'shape':list(r.shape),'tipo':g.tipo,'pontos':[p[0] for p in P],'cel':[None if x is None else [list(map(int,x[0])),x[1],x[2],x[3]] for x in L]}
    os.makedirs(CEL,exist_ok=True); json.dump(d,open(c,'w')); return d
async def rodada(fs,m,run,cel):
    fim=f"{SAIDA}/{m}/{run.replace('/','')[:10]}.npz"
    if os.path.exists(fim): return 0
    pre=f'data_run/{m}/{run}/'; _,A=await fs.lista(pre); disp={n:lm for n,_,lm in A}
    if 'meta.json' not in disp: return -1
    meta=json.loads(await fs.get(B+pre+'meta.json')); V=[v for v in variaveis(m) if v+'.om' in disp]; nt=len(meta['valid_times']); out=np.full((len(V),len(cel['cel']),nt),np.nan,np.float32)
    async def var(i,v):
        r=await omfiles.OmFileReaderAsync.from_fsspec(fs,pre+v+'.om'); T=r.shape[-1]
        async def ponto(j,c):
            if c is None: return
            x=np.ravel(await r.read_array((*c[0],slice(0,T)))); out[i,j,nt-T if T<nt else 0:][:T]=x[:nt]
        await asyncio.gather(*[ponto(j,c) for j,c in enumerate(cel['cel'])])
    await asyncio.gather(*[var(i,v) for i,v in enumerate(V)])
    os.makedirs(os.path.dirname(fim),exist_ok=True); tmp=fim+'.tmp.npz'
    np.savez_compressed(tmp,v=out,vars=np.array(V),pontos=np.array(cel['pontos']),validos=np.array(meta['valid_times']),ref=meta['reference_time'],criado=meta.get('created_at',''),disponivel=np.array([disp[v+'.om'] for v in V])); os.replace(tmp,fim); return 1
async def trabalha(tarefas,conc,k,q):
    fs=await FS(conc).abre(); t=time.time(); feito=0; cels={}; sem=asyncio.Semaphore(3)
    async def um(m,run):
        nonlocal feito
        async with sem:
            try:
                r=await rodada(fs,m,run,cels.setdefault(m,json.load(open(f'{CEL}/{m}.json')))); feito+=r==1
                if r==-1: print('sem meta',m,run,flush=True)
            except Exception as e: print('ERRO',m,run,type(e).__name__,str(e)[:160],flush=True)
            if k==0 and feito%20==5: print(f'  proc0: {feito}/{len(tarefas)} rodadas, {fs.n/(time.time()-t):.0f} ped/s, {fs.b/1e6:.0f} MB, {fs.falhas} falhas',flush=True)
    await asyncio.gather(*[um(*x) for x in tarefas]); q.put((feito,fs.n,fs.b,fs.falhas)); await fs.fecha()
def proc(tarefas,conc,k,q): asyncio.run(trabalha(tarefas,conc,k,q))
async def prepara(modelos):
    fs=await FS(200).abre(); T=[]
    async def m1(m):
        R=[]
        for a in [y for y in (await fs.lista(f'data_run/{m}/'))[0] if y.isdigit()]:
            for me in (await fs.lista(f'data_run/{m}/{a}/'))[0]:
                dias=(await fs.lista(f'data_run/{m}/{a}/{me}/'))[0]
                for d,h in zip(dias,await asyncio.gather(*[fs.lista(f'data_run/{m}/{a}/{me}/{d}/') for d in dias])): R+=[f'{a}/{me}/{d}/{x}' for x in h[0]]
        if not R: print('sem rodadas',m,flush=True); return
        for run in (R[len(R)//2],R[-4],R[1]):
            _,A=await fs.lista(f'data_run/{m}/{run}/'); n=[x for x,_,_ in A]
            if 'temperature_2m.om' in n or 'pressure_msl.om' in n: break
        c=await celulas(fs,m,f"data_run/{m}/{run}/{'temperature_2m' if 'temperature_2m.om' in n else 'pressure_msl'}.om"); print(f'{m:34}{len(R)} rodadas {R[0]} .. {R[-1]} grade {c["tipo"]} {c["shape"]} SP={c["cel"][0][1:] if c["cel"][0] else None}',flush=True); T.extend((m,r) for r in R)
    for x in await asyncio.gather(*[m1(m) for m in modelos],return_exceptions=True):
        if isinstance(x,Exception): print('ERRO preparo',type(x).__name__,x,flush=True)
    await fs.fecha(); return T
if __name__=='__main__':
    M=sys.argv[1].split(','); P,C=int(sys.argv[2]),int(sys.argv[3]); T=asyncio.run(prepara(M)); T.sort(key=lambda x:x[1]); lim=int(sys.argv[4]) if len(sys.argv)>4 else None
    T=[(m,r) for m,r in T if not os.path.exists(f"{SAIDA}/{m}/{r.replace('/','')[:10]}.npz")][:lim]; print(len(T),'rodadas a baixar',flush=True); t=time.time(); q=mp.Queue()
    ps=[mp.Process(target=proc,args=(T[k::P],C,k,q)) for k in range(P)]; [p.start() for p in ps]; R=[q.get() for _ in ps]; [p.join() for p in ps]
    print(f'feito {sum(r[0] for r in R)} rodadas, {sum(r[1] for r in R)} pedidos, {sum(r[2] for r in R)/1e6:.0f} MB, {sum(r[3] for r in R)} falhas, {time.time()-t:.0f}s',flush=True)
