"""H-A1 (written before running): anchoring on the station's own shrunk same-hour error, plus 'today minus the days that formed the anchor', removes most of the 14.7 % loss at unseen cities.
Kill: loss at unseen cities still > 7 % of the seen v3, or seen cities > 1 % worse than v3."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,agn,numpy as np
D=A.carrega(chaves=['T','obs','I_dew','I_cloud','I_ws','I_wd','I_gust','I_pres','I_rad','G_cape','G_cloud']); B=A.blocos(meses=4); X,N,an,mu=agn.atributos(D,A.LAT,A.LON); y=D['obs'][...,0][...,None]
v,modo=sys.argv[1],sys.argv[2]; sem=[i for i,n in enumerate(N) if not n.startswith('dev_')]; Z,al,b={'agn':(X,y-an,an),'agn_semdev':(X[...,sem],y-an,an),'agn_bruto':(X,y-mu,mu)}[v]
P=(A.deixa_fora if modo=='fora' else A.caminhada)(Z,al,B,passo=3)+b; np.save(f's2/{v}_{modo}.npy',P)
if v=='agn' and modo=='visto': np.save('s2/ancora.npy',np.where(np.isfinite(P),an,np.nan))
print(v,modo,'ok')
