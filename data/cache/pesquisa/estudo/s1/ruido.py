"""Noise floor of the truth itself: pairs of nearby stations, hourly, explore tier. If two thermometers 5-20 km apart differ by x, no model for a point can beat ~x/sqrt(2) without station-specific memory."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,numpy as np,json,warnings; warnings.simplefilter('ignore')
O=np.load(A.R+'/explora/OBS_todos.npy'); V=np.load(A.R+'/explora/OBS_vizinhos.npy'); p=json.load(open(A.R+'/explora/pontos.json')); v=json.load(open(A.R+'/explora/vizinhos.json')); n=O.shape[1]
nomes=p['pontos']+[x['cod'] for x in v]; la=np.array(p['lat']+[x['lat'] for x in v]); lo=np.array(p['lon']+[x['lon'] for x in v]); el=np.array(p['elev']+[x['alt'] for x in v]); T=np.concatenate([O,V])[...,0]
r=np.radians; d=lambda i,j:6371*2*np.arcsin(np.sqrt(np.sin(r(la[j]-la[i])/2)**2+np.cos(r(la[i]))*np.cos(r(la[j]))*np.sin(r(lo[j]-lo[i])/2)**2)); so,_=A.sol(n,la,lo)
for c in range(4):
    print('==',nomes[c])
    for j in sorted(range(len(nomes)),key=lambda j:d(c,j)):
        if j==c or not 0<d(c,j)<62: continue
        x=T[c]-T[j]; ok=np.isfinite(x)
        if ok.sum()<4000: continue
        h=so[c].astype(int); b=np.array([np.nanmean(x[h==k]) for k in range(24)])[h]; z=x-b; dia=np.nanmean(z.reshape(-1,24),1)
        print(f'  {nomes[j]:20}{d(c,j):5.0f} km {el[j]-el[c]:+6.0f} m  vies {np.nanmean(x):+.2f}  MAE bruto {np.nanmean(np.abs(x)):.2f}  sem vies por hora {np.nanmean(np.abs(z)):.2f}  dp {np.nanstd(z):.2f}')
