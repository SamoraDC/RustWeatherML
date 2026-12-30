"""Leitura pontual do armazem aberto do Open-Meteo (S3, anonimo). So pedacos dos pontos pedidos sao transferidos."""
import asyncio,aiohttp,re,html,json,math,os,sys,urllib.parse,numpy as np,omfiles
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
COORD=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','dados','celulas')
B='https://openmeteo.s3.us-west-2.amazonaws.com/'; UA={'User-Agent':'weather-research-client/1.0'}
class FS:
    """Sistema de arquivos minimo aceito pelo omfiles: tamanho vem da listagem, leituras por faixa de bytes."""
    async_impl=True
    def __init__(s,conc):
        s.conc=conc; s.tam={}; s.n=0; s.b=0; s.falhas=0
    async def abre(s):
        s.sem=asyncio.Semaphore(s.conc)
        s.sess=aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=s.conc,ttl_dns_cache=300),headers=UA,timeout=aiohttp.ClientTimeout(total=45,connect=15)); return s
    async def fecha(s): await s.sess.close()
    async def get(s,url,h=None):
        for t in range(7):
            try:
                async with s.sem:
                    async with s.sess.get(url,headers=h) as r:
                        if r.status in(200,206): d=await r.read(); s.n+=1; s.b+=len(d); return d
                        if r.status==404: raise FileNotFoundError(url)
                        await r.read()
            except (aiohttp.ClientError,asyncio.TimeoutError,OSError) as e:
                if isinstance(e,FileNotFoundError): raise
            s.falhas+=1; await asyncio.sleep(min(20,0.5*2**t))
        raise IOError('desisti de '+url)
    async def _size(s,path): return s.tam[path]
    async def _cat_file(s,path,start=None,end=None,**k): return await s.get(B+urllib.parse.quote(path),{'Range':f'bytes={start}-{end-1}'} if start is not None else None)
    async def lista(s,prefixo,delim='/'):
        dirs,arqs,tok=[],[],None
        while True:
            q={'list-type':'2','prefix':prefixo,'max-keys':'1000'}
            if delim: q['delimiter']=delim
            if tok: q['continuation-token']=tok
            x=(await s.get(B+'?'+urllib.parse.urlencode(q))).decode()
            dirs+=[html.unescape(d)[len(prefixo):-1] for d in re.findall(r'<CommonPrefixes><Prefix>([^<]+)',x)]
            for k,lm,sz in re.findall(r'<Key>([^<]+)</Key><LastModified>([^<]+)</LastModified>.*?<Size>(\d+)</Size>',x):
                k=html.unescape(k); s.tam[k]=int(sz); arqs.append((k[len(prefixo):],int(sz),lm))
            m=re.search(r'<NextContinuationToken>([^<]+)',x)
            if not m: return dirs,arqs
            tok=html.unescape(m[1])
# ---- grades
def _lcc(lat1,lat2,lat0,lon0,R):
    r=math.radians; n=math.sin(r(lat1)) if abs(lat1-lat2)<1e-9 else math.log(math.cos(r(lat1))/math.cos(r(lat2)))/math.log(math.tan(math.pi/4+r(lat2)/2)/math.tan(math.pi/4+r(lat1)/2))
    F=math.cos(r(lat1))*math.tan(math.pi/4+r(lat1)/2)**n/n; rho0=R*F/math.tan(math.pi/4+r(lat0)/2)**n
    def f(lat,lon):
        rho=R*F/math.tan(math.pi/4+r(lat)/2)**n; th=n*r(((lon-lon0+180)%360)-180); return rho*math.sin(th),rho0-rho*math.cos(th)
    return f
def _laea(lat0,lon0,R):
    r=math.radians
    def f(lat,lon):
        p,l=r(lat),r(lon-lon0); p0=r(lat0); k=math.sqrt(2/(1+math.sin(p0)*math.sin(p)+math.cos(p0)*math.cos(p)*math.cos(l)))
        return R*k*math.cos(p)*math.sin(l),R*k*(math.cos(p0)*math.sin(p)-math.sin(p0)*math.cos(p)*math.cos(l))
    return f
PROJ={'ncep_hrrr_conus':_lcc(38.5,38.5,0,-97.5,6371229.),'ncep_nbm_conus':_lcc(25.,25.,0,-95.,6371200.),'metno_nordic_pp':_lcc(63.,63.,63.,15.,6371229.),'ukmo_uk_deterministic_2km':_laea(54.9,-2.5,6371229.)}
def _gauss_o1280():
    N=1280; n=2*N; k=np.arange(1,n+1); x=np.cos(np.pi*(k-0.25)/(n+0.5))
    for _ in range(12):
        p0=np.ones_like(x); p1=x.copy()
        for j in range(2,n+1): p0,p1=p1,((2*j-1)*x*p1-(j-1)*p0)/j
        dp=n*(x*p1-p0)/(x*x-1); dx=p1/dp; x=x-dx
        if np.abs(dx).max()<1e-14: break
    lat=np.degrees(np.arcsin(x)); nl=np.where(np.arange(n)<N,20+4*np.arange(n),20+4*(n-1-np.arange(n))); return lat,nl,np.concatenate([[0],np.cumsum(nl)])
def dist(a,b,c,d):
    a,b,c,d=map(np.radians,(a,b,c,d)); return 6371*2*np.arcsin(np.sqrt(np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2))
class Grade:
    """Escolhe a celula como a API faz (cell_selection=land): custo = |desnivel| + 30*km entre as vizinhas em terra."""
    def __init__(s,modelo): s.m=modelo
    async def carrega(s,fs):
        base=f'data/{s.m}/static/'; await fs.lista(base,None); s.meta=json.loads(await fs.get(B+base+'meta.json')); w=s.meta.get('crs_wkt','')
        s.hs=await omfiles.OmFileReaderAsync.from_fsspec(fs,base+'HSURF.om') if base+'HSURF.om' in fs.tam else None
        s.bb=[float(v) for v in re.search(r'BBOX\[([^\]]+)',w)[1].split(',')] if 'BBOX' in w else None
        s.tipo='o1280' if 'O1280' in w else 'nativa' if 'ICON Native' in w else 'proj' if s.m in PROJ else 'latlon'
        if s.tipo=='o1280':
            c=os.path.join(COORD,'o1280.npz')
            if not os.path.exists(c): la,nl,of=_gauss_o1280(); np.savez(c,la=la,nl=nl,of=of)
            z=np.load(c); s.la,s.nl,s.of=z['la'],z['nl'],z['of']
        if s.tipo=='nativa':
            c=f'{COORD}/{s.m}_coord.npy'
            if not os.path.exists(c):
                src=s.m if base+'coordinates.om' in fs.tam else 'dwd_icon_global_native'
                if src!=s.m: await fs.lista(f'data/{src}/static/',None)
                r=await omfiles.OmFileReaderAsync.from_fsspec(fs,f'data/{src}/static/coordinates.om'); partes={}
                for nome in ('latitude','longitude','lat','lon','clat','clon'):
                    try: f=await r.get_child_by_name(nome) if asyncio.iscoroutinefunction(r.get_child_by_name) else r.get_child_by_name(nome); f=(await f) if asyncio.iscoroutine(f) or asyncio.isfuture(f) else f
                    except Exception: continue
                    partes[nome[:3] if nome[0]=='l' else nome]=np.ravel(await f.read_array(tuple(slice(0,k) for k in f.shape)))
                np.save(c,np.stack([partes.get('lat',partes.get('clat')),partes.get('lon',partes.get('clon'))]))
            s.co=np.load(c)
        return s
    async def alt(s,sel): 
        if s.hs is None: return None
        return await s.hs.read_array(sel)
    async def celula(s,shape,lat,lon,elev):
        """devolve (indices, lat, lon, altitude) no arranjo original do arquivo"""
        if s.tipo=='o1280':
            j=int(np.argmin(np.abs(s.la-lat))); cand=[]
            for jj in range(max(0,j-1),min(len(s.la),j+2)):
                k=int(round(((lon+360)%360)/360*s.nl[jj])); cand+=[(jj,(k+d)%s.nl[jj]) for d in(-1,0,1)]
            pts=[(int(s.of[jj]+kk),s.la[jj],((kk*360/s.nl[jj]+180)%360)-180) for jj,kk in cand]; idx=[(0,p[0]) for p in pts]
        elif s.tipo=='nativa':
            la,lo=(s.co[0],s.co[1]) if s.co.shape[0]==2 else (s.co[...,0].ravel(),s.co[...,1].ravel())
            if np.nanmax(np.abs(la))<1.6: la,lo=np.degrees(la),np.degrees(lo)
            perto=np.flatnonzero((np.abs(la-lat)<0.6)&(np.abs(((lo-lon+180)%360)-180)<1.2)); d=dist(lat,lon,la[perto],lo[perto]); o=perto[np.argsort(d)[:10]]
            pts=[(int(i),float(la[i]),float(lo[i])) for i in o]; idx=[(0,p[0]) for p in pts]
        else:
            ny,nx=shape[0],shape[1]
            if s.tipo=='proj':
                f=PROJ[s.m]; x1,y1=f(s.bb[0],s.bb[1]); x2,y2=f(s.bb[2],s.bb[3]); x,y=f(lat,lon); dx,dy=(x2-x1)/(nx-1),(y2-y1)/(ny-1); s.passo=(dx,dy)
                i,j=round((x-x1)/dx),round((y-y1)/dy); ok=0<=i<nx and 0<=j<ny
                return ((j,i),lat,lon,None) if ok else None
            dy,dx=(s.bb[2]-s.bb[0])/(ny-1),(s.bb[3]-s.bb[1])/(nx-1); j,i=round((lat-s.bb[0])/dy),round((lon-s.bb[1])/dx)
            if not(-1<=j<=ny and -1<=i<=nx+1): return None
            idx=[(jj,ii%nx) for jj in range(max(0,j-1),min(ny,j+2)) for ii in range(i-1,i+2) if (0<=ii<nx or nx*dx>359)]; pts=[(None,s.bb[0]+jj*dy,s.bb[1]+ii*dx) for jj,ii in idx]
        d=np.array([dist(lat,lon,p[1],p[2]) for p in pts])
        if s.hs is None: k=int(np.argmin(d)); return idx[k],pts[k][1],pts[k][2],None
        h=np.array([float(np.ravel(a)[0]) for a in await asyncio.gather(*[s.alt(t if len(s.hs.shape)==2 else t[1:]) for t in idx])]); k=int(np.argmin(d))
        if h[k]>-900 and abs(h[k]-elev)<=100: return idx[k],float(pts[k][1]),float(pts[k][2]),float(h[k])
        custo=np.where(h>-900,np.abs(h-elev)+30*d,np.inf); k=int(np.argmin(custo)) if np.isfinite(custo).any() else int(np.argmin(d)); return idx[k],float(pts[k][1]),float(pts[k][2]),float(h[k])
