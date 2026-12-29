"""Is the station's mean error the same at 0-6 h and at 24/48/72 h? (needed to learn site correction from the cheap short-lead archive). Kill: correlation 0-6 h vs 24 h below 0.8."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,numpy as np,warnings; warnings.simplefilter('ignore')
D=A.carrega(chaves=['T','obs','Z_T']); y=D['obs'][...,0]; so,es=A.sol(y.shape[1],A.LAT,A.LON); q=(es*4%4).astype(int); hb=(so//3).astype(int); E=[y-np.nanmean(D['Z_T'][:14],-1)]+[y-np.nanmean(D['T'][:,:,l],-1) for l in range(3)]
G=np.stack([[np.nanmean(e[c][(hb[c]==h)&(q[c]==s)]) for c in range(14) for h in range(8) for s in range(4)] for e in E]); print('media do erro por cidade x 3 h x estacao: correlacao com lead 0:',[round(float(np.corrcoef(G[0],G[k])[0,1]),3) for k in(1,2,3)],'| dp',G.std(1).round(3),'| dp da diferenca para lead 0',[round(float((G[k]-G[0]).std()),3) for k in(1,2,3)])
for nome,m in zip(A.M7,range(7)):
    e=[y-D['Z_T'][:14,:,m]]+[y-D['T'][:,:,l,m] for l in range(3)]; g=np.stack([[np.nanmean(x[c][(hb[c]==h)&(q[c]==s)]) for c in range(14) for h in range(8) for s in range(4)] for x in e]); ok=np.isfinite(g).all(0); print(f'  {nome:24}',[round(float(np.corrcoef(g[0][ok],g[k][ok])[0,1]),3) for k in(1,2,3)],'dp dif',[round(float((g[k]-g[0])[ok].std()),2) for k in(1,2,3)])
A.registra('s1_invariancia',tipo='descritivo',corr=[float(np.corrcoef(G[0],G[k])[0,1]) for k in(1,2,3)])
