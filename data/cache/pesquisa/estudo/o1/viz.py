"""Neighbours beyond the own-station model, 4 Brazilian cities. usage: viz.py delta arms
bpro = trees with the 46 own-station features trained on the 4 cities; bviz = + 13 physical neighbour features; bvizp = the same 13 taken from another day of the month (negative control);
aviz = pooled 14-city trees + the 13 columns (missing outside Brazil); avizp = its control. All on top of the raft5 table."""
import sys; sys.path[:0]=['/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo','/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/o1']
from comum import *
import time
delta=int(sys.argv[1]); bra=sys.argv[2].split(','); sem=[int(x) for x in(sys.argv[3] if len(sys.argv)>3 else '1,2,3').split(',')]; D=dados(viz=True); P=prepara(D,delta); XV=vizinhos(D,P,delta); del D; XP=A.permuta_dias(XV,11) if any(b.endswith('p') for b in bra) else None; N=nomes(P)+NVIZ
S={f'{b}_s{s}':arr() for b in bra for s in sem}; ti=time.time(); imp={b:np.zeros(len(N)) for b in bra}
def vv(X,c,t,h): o=np.full((len(c),X.shape[-1]),np.nan,np.float32); s=c<4; o[s]=X[c[s],t[s],h[s]-1]; return o
for ib,(a,b) in enumerate(BL):
    lim=a-A.EMBARGO; tb=dict(np.load(f'{AQ}/tab_d{delta}_b{ib}.npz'))
    for br in bra:
        so_br=br[0]=='b'; cg,tg,hg=grade(P,a,b,BR); mg=memoria(P,tb,cg,tg,hg)['raft5']; G=linhas(P,cg,tg,hg,mg); X=None if br=='bpro' else XP if br.endswith('p') else XV
        if X is not None: G=np.concatenate([G,vv(X,cg,tg,hg)],1)
        lote=[]
        for s in sem:
            c,t,h=sorteia(P,lim,.3 if so_br else .12,s*100+ib,BR if so_br else None); m=memoria(P,tb,c,t,h)['raft5']; y=P['e'][c,t+h]-m; Z=linhas(P,c,t,h,m)
            if X is not None: Z=np.concatenate([Z,vv(X,c,t,h)],1)
            lote.append((Z,y,s))
        for s,g in zip(sem,treina_lote(lote)): S[f'{br}_s{s}'][cg,tg-T0,hg-1]=mg+g.predict(G,num_threads=A.GBDT['num_threads']).astype(np.float32); f=g.feature_importance('gain'); imp[br][:len(f)]+=f
        del lote
    print('bloco',ib,len(y),f'{time.time()-ti:.0f}s',flush=True)
    for k,x in S.items(): np.save(f'{AQ}/p_{k}_d{delta}.npy',x)
for br in bra: i=np.argsort(-imp[br])[:22]; print(br,'ganho das variaveis (%)',{N[q]:round(100*imp[br][q]/imp[br].sum(),1) for q in i},'| vizinhos somam',round(100*imp[br][len(N)-len(NVIZ):].sum()/imp[br].sum(),1))
print('fim',f'{time.time()-ti:.0f}s')
