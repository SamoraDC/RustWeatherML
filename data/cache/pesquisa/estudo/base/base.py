import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,numpy as np,glob
D=A.carrega(chaves=['obs']); y=D['obs'][...,0][...,None]
for v in('v3_visto','agn_visto','agn_fora'):
    F=sorted(glob.glob(f'base/{v}_s*.npy')); L=[np.load(f) for f in F]; M=np.mean(L,0); np.save(f'base/{v}.npy',M); print(f'{v:10} {len(F)} sementes | MAE media {np.nanmean(np.abs(y-M)):.4f} | cada uma',[round(float(np.nanmean(np.abs(y-x))),4) for x in L],'| antecedencias',np.nanmean(np.abs(y-M),(0,1)).round(4))
