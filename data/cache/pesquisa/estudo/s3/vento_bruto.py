import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,agn,numpy as np,warnings; warnings.simplefilter('ignore')
D=A.carrega(chaves=['WS','WD','WG','I_ws','I_wd','I_gust','obs']); o=D['obs']; n=o.shape[1]; a=A.hora(2025,2,1); WS=D['WS'].copy(); WD=D['WD'].copy(); WG=D['WG'].copy(); K=1/3.6 if np.nanmean(D['I_ws'])>6 else 1.; WS[...,2]=D['I_ws'][...,0]*K; WD[...,2]=D['I_wd'][...,0]; WG[...,2]=D['I_gust'][...,0]*K
so,_=A.sol(n,A.LAT,A.LON); w=o[...,2]; g=o[...,4]; f=lambda x:np.round(np.nanmean(x),2)
print('vento medio obs / modelo, razao, MAE bruto (media dos 8), MAE com ancora 12 d, MAE clima (media movel da hora), MAE persistencia 24 h | lead 1, desde fev/2025')
R=[]
for c in range(14):
    m=np.nanmean(WS[c,:,0],-1); an=np.maximum(0,m+agn.memoria(w[c]-m,24,12.)[0]); cl=agn.memoria(w[c],24,20.,ka=1.)[0]; s=slice(a,n); ok=np.isfinite(w[c])&np.isfinite(m); ok[:a]=False; mae=lambda p:np.abs(w[c]-p)[ok].mean(); r=[w[c][ok].mean(),m[ok].mean(),w[c][ok].mean()/m[ok].mean(),mae(m),mae(an),np.nanmean(np.abs(w[c]-cl)[ok]),np.nanmean(np.abs(w[c]-A.atras(w,24)[c])[ok])]; R.append(r); print(f'{A.CID[c]:20}',*[f'{x:6.2f}' for x in r],f'calmo {100*np.mean(w[c][ok]==0):.0f}%  rajada relatada {100*np.isfinite(g[c][ok]).mean():.0f}%')
print('media               ',*[f'{x:6.2f}' for x in np.mean(R,0)])
print('por modelo, MAE lead1 (todas):',dict(zip(A.M7+['ukmo'],[f(np.abs(w-WS[:,:,0,m])[:,a:]) for m in range(8)])))
for l in range(3): m=np.nanmean(WS[:,:,l],-1); print('lead',l+1,'MAE media dos modelos',f(np.abs(w-m)[:,a:]),'corr media por cidade',np.round(np.mean([np.corrcoef(w[c,a:][k],m[c,a:][k])[0,1] for c in range(14) for k in [np.isfinite(w[c,a:])&np.isfinite(m[c,a:])]]),3))
r=np.radians(WD[:,:,0]); u=np.nanmean(-WS[:,:,0]*np.sin(r),-1); v=np.nanmean(-WS[:,:,0]*np.cos(r),-1); d=np.degrees(np.arctan2(-u,-v))%360; e=np.abs((o[...,3]-d+180)%360-180); k=(np.hypot(u,v)>=2)
print('direcao, erro circular medio lead 1 quando previsto >= 2 m/s:',{A.CID[c]:int(np.nanmean(e[c,a:][k[c,a:]])) for c in range(14)})
