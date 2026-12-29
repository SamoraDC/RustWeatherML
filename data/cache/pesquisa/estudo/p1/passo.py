"""Is the large D(0) an initial shock? Split D(0)=<(F0-F1)^2> and D(1) by hour within the 6-h cycle (0 = analysis step), slow bias removed per hour of day."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1')
from comum import *
d=np.load(P1+'/_d.npy'); e=np.load(P1+'/_e.npy'); hc=np.arange(ND*24)%6; E0=np.load(P1+'/_e.npy',mmap_mode='r'); R={}
P0=np.load(A.R+'/explora_v3_lead0.npy').reshape(14,-1); Z=np.load(A.R+'/explora/Z_T.npy')[:14]; o=np.load(A.R+'/explora/obs.npy')[...,0]; r0=o-np.nanmean(Z,-1)-P0
for gn,cs in(('BR',BR),('OUT',OUT)):
    for m in range(7):
        c2=[c for c in cs if not NINHO[c,m]]; f=lambda x,k:[round(float(np.mean([np.nanmean(x[c][hc==s][:,k,m]**2) for c in c2])),2) for s in range(6)]; R[f'{gn}|{CURTO[m]}']=dict(D0=f(d,0),D1=f(d,1),mse0=f(e,0),mse1=f(e,1)); print(gn,CURTO[m].ljust(7),'D0 by step',R[f'{gn}|{CURTO[m]}']['D0'],'D1',R[f'{gn}|{CURTO[m]}']['D1'],'| MSE obs age0',R[f'{gn}|{CURTO[m]}']['mse0'],'age1',R[f'{gn}|{CURTO[m]}']['mse1'])
    x=[round(float(np.mean([np.nanmean(np.abs(r0[c][hc==s])) for c in cs])),3) for s in range(6)]; R[f'{gn}|v3_day0_mae']=x; print(gn,'corrected 0-6 h forecast, MAE by step',x)
json.dump(R,open(P1+'/passo.json','w'),indent=1)
