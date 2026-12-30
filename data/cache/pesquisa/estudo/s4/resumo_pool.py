import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,numpy as np,glob
D=A.carrega(chaves=['obs']); y=D['obs'][...,0][...,None]; a=A.hora(2025,2,1); pe=lambda Z:np.where(np.arange(y.shape[1])[None,:,None]>=a,np.abs(y-Z),np.nan); M=lambda p:np.mean([np.load(f) for f in sorted(glob.glob(p))],0); v3=pe(np.load('base/v3_visto.npy')); fi=pe(np.load('s4/filtro_p618+lead.npy')); R={'filtro':fi}
for k in('U14','UP','UPC','ZP','S14','SPC'):
    F=glob.glob(f's4/{k}_s*.npy')
    if F: R[k+f' ({len(F)})']=pe(M(f's4/{k}_s*.npy'))
for k,l in R.items():
    u,h,w,z=A.ganho(v3,l),A.ganho(v3,l,cid=range(4)),A.ganho(fi,l),A.ganho(fi,l,cid=range(4)); print(f"{k:10} MAE {np.nanmean(l,(0,1)).round(4)} Brasil {np.nanmean(l[:4],(0,1)).round(4)} | contra v3: {u['ganho']:+.2f}% {u['ic95']} Brasil {h['ganho']:+.2f}% {h['ic95']} | contra filtro: {w['ganho']:+.2f}% {w['ic95']} Brasil {z['ganho']:+.2f}% | {list(u['por_cidade'].values())}"); A.registra('s4_arv_'+k,tipo='H-A2/A4/A8',contra_v3=u['ganho'],ic=u['ic95'],brasil=h['ganho'],ic_br=h['ic95'],contra_filtro=w['ganho'],ic_f=w['ic95'])
