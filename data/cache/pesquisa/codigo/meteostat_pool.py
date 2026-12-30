"""Observacoes horarias dos aeroportos do conjunto ampliado, do arquivo aberto do Meteostat (mesma fonte que o projeto usa em Oslo)."""
import urllib.request,urllib.error,gzip,json,os,sys,time
from concurrent.futures import ThreadPoolExecutor
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','dados'); S=D+'/meteostat_pool'; os.makedirs(S,exist_ok=True)
def pega(u,t=6):
    for k in range(t):
        try:
            with urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'weather-research-client/1.0'}),timeout=60) as r: return r.read()
        except urllib.error.HTTPError as e:
            if e.code==404: return None
            time.sleep(3*(k+1))
        except Exception: time.sleep(3*(k+1))
    return b''
f=D+'/pool/meteostat_estacoes.json.gz'
if not os.path.exists(f):
    b=pega('https://data.meteostat.net/stations/lite.json.gz') or pega('https://bulk.meteostat.net/v2/stations/lite.json.gz'); open(f,'wb').write(b)
b=open(f,'rb').read(); L=json.loads(gzip.decompress(b) if b[:2]==b'\x1f\x8b' else b); ic={}
for s in L:
    i=(s.get('identifiers') or {}).get('icao')
    if i: ic.setdefault(i,s['id'])
P=[p for p in json.load(open(D+'/pool/pool.json')) if p[4]=='metar']; ok=[(p[0],ic[p[0]]) for p in P if p[0] in ic]; print(len(L),'estacoes Meteostat;',len(ok),'de',len(P),'aeroportos casados; sem par:',[p[0] for p in P if p[0] not in ic][:40],flush=True)
json.dump(dict(ok),open(D+'/pool/icao_meteostat.json','w'))
def um(a):
    (icao,i),y=a; f=f'{S}/{icao}_{y}.csv.gz'
    if os.path.exists(f): return 1
    b=pega(f'https://data.meteostat.net/hourly/{y}/{i}.csv.gz')
    if not b: return 0 if b is None else -1
    open(f+'.tmp','wb').write(b); os.replace(f+'.tmp',f); return 1
with ThreadPoolExecutor(4) as ex: R=list(ex.map(um,[(x,y) for y in (2025,2024,2026) for x in ok]))
print('baixados',R.count(1),'inexistentes',R.count(0),'falhas',R.count(-1),flush=True)
