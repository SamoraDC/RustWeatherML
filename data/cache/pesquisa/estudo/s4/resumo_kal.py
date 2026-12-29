import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,numpy as np,glob
D=A.carrega(chaves=['obs']); y=D['obs'][...,0][...,None]; a=A.hora(2025,2,1)
def perda(P): L=np.abs(y-P); L[:,:a]=np.nan; return L
M=lambda p:np.mean([np.load(f) for f in sorted(glob.glob(p))],0); R=dict(v3_visto=np.load('base/v3_visto.npy'),agn_visto=np.load('base/agn_visto.npy'),agn_fora=np.load('base/agn_fora.npy'),ancora_EW=np.load('base/ancora.npy'),filtro=np.load('s4/kal_ancora.npy'))
for k in('visto','fora'):
    if glob.glob(f's4/kal_{k}_s*.npy'): R['filtro+arvores_'+k]=M(f's4/kal_{k}_s*.npy')
b=perda(R['v3_visto'])
for k,P in R.items():
    l=perda(P); g=A.ganho(b,l); h=A.ganho(b,l,cid=range(4)); print(f"{k:24} MAE {np.nanmean(l,(0,1)).round(4)} | contra v3: todas {g['ganho']:+.2f}% {g['ic95']} | Brasil {h['ganho']:+.2f}% {h['ic95']} | {list(g['por_cidade'].values())}"); A.registra('s4_'+k,tipo='H-A8',todas=g['ganho'],ic=g['ic95'],brasil=h['ganho'],ic_br=h['ic95'],prior='23 pontos externos')
