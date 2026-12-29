"""Ordem de compra de previsoes com antecedencia fixa: intercala Sudeste, resto do Brasil e mundo (2x), no Brasil por ponto mais distante dos ja escolhidos; no mundo por sorteio (semente 20261224), porque o mais distante escolheria ilhas remotas, que nao representam cidades. Completude medida so em 2024-08..2025-07."""
import json,os,sys,gzip,numpy as np,datetime as dt
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from locais import CIDADES,VIZINHOS,EXTERNOS
from concurrent.futures import ProcessPoolExecutor
import monta as M, monta_zero as Z
D=M.R; P=[tuple(p) for p in json.load(open(D+'/pool/pool.json'))]; T0=list(CIDADES+VIZINHOS+EXTERNOS); i0=M.H0(dt.date(2024,8,1)); n=365*24
def ms(p):
    """fracao de horas com temperatura medida (nao preenchida por modelo)"""
    import polars as pl
    if p[4]=='inmet': return float(np.isfinite(Z.inmet(p[0],i0,n,p[3])[:,0]).mean())
    s=0
    for y in(2024,2025):
        f=f'{D}/meteostat_pool/{p[0]}_{y}.csv.gz'
        if not os.path.exists(f): continue
        d=pl.read_csv(gzip.open(f).read(),infer_schema=False); h=np.array([M.H0(dt.date(int(a),int(b),int(c)))+int(e) for a,b,c,e in zip(d['year'],d['month'],d['day'],d['hour'])])-i0; ok=(~d['temp_source'].fill_null('').is_in(['','dwd_mosmix'])&d['temp'].is_not_null()).to_numpy(); s+=int(((h>=0)&(h<n)&ok).sum())
    return s/n
if __name__=='__main__':
    with ProcessPoolExecutor(12) as ex: c=np.array(list(ex.map(ms,P,chunksize=8)))
    la=np.array([p[1] for p in P]); lo=np.array([p[2] for p in P]); br=np.array([p[4]=='inmet' for p in P]); d4=np.min([Z.dist(la,lo,q[1],q[2]) for q in T0[:4]],0); G=[np.flatnonzero(br&(d4<600)&(c>=.85)),np.flatnonzero(br&(d4>=600)&(c>=.85)),np.flatnonzero(~br&(c>=.85))]; print('elegiveis: SE',len(G[0]),'resto BR',len(G[1]),'mundo',len(G[2]))
    sorte=dict(zip(G[2].tolist(),np.random.default_rng(20261224).permutation(len(G[2])).tolist())); perto=np.min([Z.dist(la,lo,q[1],q[2]) for q in T0],0); O=[]; livres=[set(g.tolist()) for g in G]
    while any(livres):
        for g in(0,2,1,2):
            if not livres[g]: continue
            L=np.array(sorted(livres[g])); k=int(L[np.argmax(perto[L])]) if g<2 else min(livres[g],key=sorte.get); livres[g].discard(k); O.append(k); perto=np.minimum(perto,Z.dist(la,lo,la[k],lo[k]))
    json.dump([P[k] for k in O],open(D+'/pool/ordem.json','w')); json.dump({P[i][0]:round(float(c[i]),3) for i in range(len(P))},open(D+'/pool/completude_2024_25.json','w')); print(len(O),[P[k][0] for k in O[:80]])
