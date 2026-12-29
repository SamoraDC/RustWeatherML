"""Le os ZIPs anuais do INMET e grava uma serie horaria por estacao (hora UTC; NaN = falta)."""
import zipfile,sys,os,re,json,io,datetime as dt
os.environ['POLARS_MAX_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,polars as pl
from multiprocessing import Pool
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'); Z=os.path.join(R,'..','inmet'); S=os.path.join(R,'dados','inmet')
V=['chuva','pressao','p_max','p_min','radiacao','temp','orvalho','t_max','t_min','td_max','td_min','ur_max','ur_min','ur','vento_dir','rajada','vento']
E0=dt.datetime(1970,1,1)
def num(s):
    s=s.strip().replace(',','.')
    if not s: return np.nan
    try: x=float(s)
    except ValueError: return np.nan
    return np.nan if x<=-9990 else x
def um(a):
    ano,nome=a
    with zipfile.ZipFile(f'{Z}/{ano}.zip') as z: L=z.read(nome).decode('latin1').splitlines()
    cab={}
    for l in L[:8]:
        k,_,v=l.partition(';'); cab[re.sub('[^A-Z]','',k.upper())[:6]]=v.strip().strip(';')
    cod=next((v for k,v in cab.items() if k.startswith('CODIGO')),None) or re.search(r'_([A-Z]\d{3})_',nome)[1]
    d=pl.read_csv('\n'.join(L[9:]).encode(),separator=';',has_header=False,infer_schema=False,truncate_ragged_lines=True,quote_char=None)
    c=d.columns; dia=d[c[0]].str.replace_all('[^0-9]',''); hora=d[c[1]].str.replace_all('[^0-9]','').str.slice(0,2)
    tt=(dia+hora+pl.lit('00')).str.to_datetime('%Y%m%d%H%M',strict=False) if False else pl.DataFrame({'s':dia+hora}).select((pl.col('s')+'00').str.to_datetime('%Y%m%d%H%M',strict=False)).to_series(); X=np.stack([d[k].str.strip_chars().str.replace(',','.',literal=True).str.replace(r'^(-?)\.','${1}0.').cast(pl.Float32,strict=False).fill_null(float('nan')).to_numpy() for k in c[2:19]],1).copy()
    X[X<=-9990]=np.nan; ok=tt.is_not_null().to_numpy(); h=(tt.dt.epoch('s')//3600).fill_null(0).to_numpy()[ok]; X=X[ok]
    g=lambda p: next((v for k,v in cab.items() if k.startswith(p)),'')
    return cod,ano,dict(nome=g('ESTACA') or nome.split('_')[4],uf=g('UF') or nome.split('_')[2],lat=num(g('LATITU')),lon=num(g('LONGIT')),alt=num(g('ALTITU'))),np.array(h,np.int64),X.astype(np.float32)
if __name__=='__main__':
    os.makedirs(S,exist_ok=True); T=[]
    for y in range(2000,2027):
        with zipfile.ZipFile(f'{Z}/{y}.zip') as z: T+=[(y,n) for n in z.namelist() if n.lower().endswith('.csv')]
    P={}
    if len(sys.argv)>1: T=T[::int(sys.argv[1])]
    with Pool(20) as p:
        for cod,ano,m,h,X in p.imap_unordered(um,T,chunksize=8): P.setdefault(cod,[]).append((ano,m,h,X))
    E={}
    def grava(a):
        cod,L=a; L.sort(key=lambda x:x[0]); hs=np.concatenate([x[2] for x in L]); 
        if not len(hs): return
        a,b=hs.min(),hs.max(); A=np.full((b-a+1,17),np.nan,np.float32)
        for _,_,h,X in L: A[h-a]=X
        np.savez_compressed(f'{S}/{cod}.npz',t0=a,x=A); m=L[-1][1]; m.update(inicio=int(a),fim=int(b),n=int(np.isfinite(A[:,5]).sum())); E[cod]=m
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(16) as ex: list(ex.map(grava,P.items()))
    json.dump(dict(variaveis=V,estacoes=E),open(f'{S}/estacoes.json','w'),ensure_ascii=False,indent=0); print(len(T),'arquivos',len(E),'estacoes')
