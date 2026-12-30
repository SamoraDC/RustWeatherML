"""Common base of the later experiments: out-of-sample hourly temperature forecasts [city,hour,lead] for 2024-08-01..2026-01-31 (2-month walk-forward, 7-day embargo).
v3_visto = production features; agn_visto = station-agnostic, city in training; agn_fora = station-agnostic, city and neighbours out of training (4-month blocks). One file per seed; base.py averages them."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,agn,numpy as np,time
v,s=sys.argv[1],int(sys.argv[2]); D=A.carrega(chaves=['T','obs','I_dew','I_cloud','I_ws','I_wd','I_gust','I_pres','I_rad','G_cape','G_cloud']); y=D['obs'][...,0][...,None]; t=time.time(); par=dict(seed=s)
if v=='v3_visto': X,N,b=A.tabela_v3(D)
else: X,N,b,mu=agn.atributos(D,A.LAT,A.LON)
del D; B=A.blocos((2024,8,1),(2026,2,1),4 if v=='agn_fora' else 2)
P=(A.deixa_fora if v=='agn_fora' else A.caminhada)(X,y-b,B,par=par,passo=2)+b; np.save(f'base/{v}_s{s}.npy',P.astype(np.float32)); 
if s==1: np.save(f'base/{"media" if v=="v3_visto" else "ancora"}.npy',b.astype(np.float32))
print(v,s,'MAE por antecedencia',np.nanmean(np.abs(y-P),(0,1)).round(4),f'{time.time()-t:.0f}s',flush=True)
