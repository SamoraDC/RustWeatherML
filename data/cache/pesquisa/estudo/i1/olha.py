import sys,os; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo')
import arnes as A,numpy as np
D=A.carrega(chaves=['T','obs','I_cloud','I_ws','I_dew','I_rad','G_cape','G_cloud','I_gust']); o=D['obs'][...,0]
print('obs range',np.nanmin(o),np.nanmax(o))
for c in range(14):
    x=o[c][np.isfinite(o[c])]; fr=np.abs(x-np.round(x)); 
    f=x*9/5+32; ff=np.abs(f-np.round(f)); u=np.unique(np.round(fr,2),return_counts=True)
    v24=[np.isfinite(o[c,A.hora(*a):A.hora(*b)]).mean().round(3) for a,b in(((2024,2,1),(2024,8,1)),((2024,8,1),(2025,5,1)),((2025,5,1),(2026,2,1)))]
    print(f"{A.CID[c]:22} n={len(x)} avail={v24} inteiros C={np.mean(fr<.01):.3f} inteiros F={np.mean(ff<.06):.3f} fracoes={dict(zip(*[a[:12].tolist() for a in u]))}")
for k in('T','I_cloud','I_ws','I_dew','I_rad','G_cape','G_cloud','I_gust'):
    x=D[k]; print(k,'finite by lead',np.isfinite(x).mean((0,1,3)).round(3),'by half-year',[np.isfinite(x[:,a:b]).mean().round(3) for a,b in((0,4392),(4392,8784),(8784,13176),(13176,17544))])
print('T finite by model/lead',np.isfinite(D['T']).mean((0,1)).round(3))
# valores em que hora faltam obs: Rio SDU fecha de noite?
for c in(0,1,2,3): 
    f=np.isfinite(o[c]); print(A.CID[c],'avail by UTC hour',[round(float(f[h::24].mean()),2) for h in range(24)])
