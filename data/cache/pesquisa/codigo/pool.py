"""Conjunto ampliado de estacoes, escolhido por REGRA e nunca por resultado:
INMET: >= 85 % das horas com temperatura entre 2025-09-22 e 2026-09-21 (ultimo ano de desenvolvimento; o cofre nao e consultado).
Mundo: aeroportos com TAF, fora do Brasil, 1 por celula de area igual de ~8 graus (maior prioridade operacional; empate por sorteio com semente 20261224), a mais de 60 km dos pontos ja usados."""
import json,gzip,os,sys,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from locais import TODOS
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','dados')
def dist(a,b,c,d):
    a,b,c,d=map(np.radians,(a,b,c,d)); return 6371*2*np.arcsin(np.sqrt(np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2))
def monta():
    e=json.load(open(D+'/inmet/estacoes.json'))['estacoes']; C=json.load(open(D+'/pool/inmet_completude.json')); P=[]
    for c in sorted(e):
        m=e[c]
        if C[c][2][0]>=.85 and all(isinstance(m[k],(int,float)) and np.isfinite(m[k]) for k in('lat','lon','alt')) and c not in('A701','A771'): P.append((c,round(m['lat'],4),round(m['lon'],4),float(round(m['alt'],1)),'inmet'))
    S=json.loads(gzip.open(D+'/pool/awc_stations.json.gz').read()); rng=np.random.default_rng(20261224); cel={}
    la0=np.array([t[1] for t in TODOS]); lo0=np.array([t[2] for t in TODOS])
    for s in S:
        t=s.get('siteType') or []
        if not('TAF' in t and 'METAR' in t) or not s.get('icaoId') or s.get('country')=='BR' or s.get('elev') is None or not -56<=s['lat']<=71: continue
        if dist(s['lat'],s['lon'],la0,lo0).min()<60: continue
        j=int((s['lat']+90)//8); larg=8/max(.2,np.cos(np.radians(j*8-86))); cel.setdefault((j,int((s['lon']+180)//larg)),[]).append(s)
    for k in sorted(cel):
        L=sorted(cel[k],key=lambda s:s['icaoId']); pr=[s['priority'] if s.get('priority') is not None else 9 for s in L]; m=min(pr); s=L[int(rng.choice([i for i,p in enumerate(pr) if p==m]))]
        P.append((s['icaoId'],round(s['lat'],4),round(s['lon'],4),float(s['elev']),'metar'))
    return P
if __name__=='__main__':
    P=monta(); json.dump(P,open(D+'/pool/pool.json','w')); W=[p for p in P if p[4]=='metar']; print(len(P),'pontos;',len(W),'aeroportos'); print(' '.join(p[0] for p in W))
