import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,numpy as np
D=A.carrega(chaves=['T','obs']); y=D['obs'][...,0][...,None]; mu=np.nanmean(D['T'],-1); L={'v3_visto':np.abs(y-mu-np.load('s2/base.npy')),'v3_semid_visto':np.abs(y-mu-np.load('s2/sem_id.npy')),'v3_semid_fora':np.abs(y-mu-np.load('s2/fora.npy')),'ancora':np.abs(y-np.load('s2/ancora.npy'))}
for v in('agn','agn_semdev','agn_bruto'):
    for m in('visto','fora'):
        if os.path.exists(f's2/{v}_{m}.npy'): L[f'{v}_{m}']=np.abs(y-np.load(f's2/{v}_{m}.npy'))
for k,l in L.items():
    g=A.ganho(L['v3_visto'],l); b=A.ganho(L['v3_visto'],l,cid=range(4)); print(f"{k:18} MAE {g['perda_b']:.4f} | contra v3 (cidade vista): todas {g['ganho']:+.2f}% {g['ic95']} | Brasil {b['ganho']:+.2f}% {b['ic95']} | {list(g['por_cidade'].values())}"); A.registra('s2_'+k,tipo='H-A1',todas=g['ganho'],ic=g['ic95'],brasil=b['ganho'],ic_br=b['ic95'])
