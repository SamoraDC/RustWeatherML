import sys,os; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo')
import arnes as A,numpy as np,json,warnings; warnings.simplefilter('ignore')
P='/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/dados/'
D=A.carrega(chaves=['obs','I_ws','I_gust','I_pres','I_cloud','G_cloud','I_rad','I_dew','I_wd','OBS_vizinhos','OBS_todos'])
print({k:x.shape for k,x in D.items()})
for k in('I_ws','I_gust','I_pres','I_cloud','G_cloud','I_rad'): x=D[k][:4,:,0,0]; print(k,'BR quantis',np.nanpercentile(x,[1,50,99]).round(2),'falta',round(float(np.isnan(x).mean()),3))
o=D['obs']; print('obs ws BR',np.nanpercentile(o[:4,:,2],[1,50,99]).round(2))
print('obs preenchidas % por cidade'); 
for c in range(14): print(f'{A.CID[c]:20}',*[f'{A.OBS[k]} {100*np.isfinite(o[c,:,k]).mean():.0f}' for k in range(10)])
v=json.load(open(P+'explora/vizinhos.json')); w=D['OBS_vizinhos']; print('vizinhos: preenchidas media %',{A.OBS[k]:round(100*float(np.isfinite(w[...,k]).mean())) for k in range(10)}); f=np.isfinite(w[...,0]).mean(1); print('estacoes com <70% de temperatura:',[(v[i]['cod'],round(float(f[i]),2)) for i in np.flatnonzero(f<.7)])
def dist(a,b,c,d):
    a,b,c,d=map(np.radians,(a,b,c,d)); return 6371*2*np.arcsin(np.sqrt(np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2))
la=np.array([x['lat'] for x in v]); lo=np.array([x['lon'] for x in v])
for c in range(4): d=dist(A.LAT[c],A.LON[c],la,lo); y=np.sin(np.radians(lo-A.LON[c]))*np.cos(np.radians(la)); x=np.cos(np.radians(A.LAT[c]))*np.sin(np.radians(la))-np.sin(np.radians(A.LAT[c]))*np.cos(np.radians(la))*np.cos(np.radians(lo-A.LON[c])); b=np.degrees(np.arctan2(y,x))%360; print(A.CID[c],'n<50',(d<50).sum(),'n<100',(d<100).sum(),'n<250',(d<250).sum(),'setores 45-135/135-225/225-315/315-45 ate 250:',[int((((b-m)%360<90)&(d<250)).sum()) for m in(45,135,225,315)],'SO(180-270)',int(((b>=180)&(b<270)&(d<250)).sum()),'SO<100',int(((b>=180)&(b<270)&(d<100)).sum()))
for f in('explora_v3.npy','explora_v3_lead0.npy'): x=np.load(P+f); print(f,x.shape,'cobre',np.flatnonzero(np.isfinite(x.reshape(14,17544,-1)[:,:,0]).any(0))[[0,-1]],'media',np.nanmean(x).round(3),'MAE se for previsao',np.nanmean(np.abs(o[...,0]-x.reshape(14,17544,-1)[:,:,0])).round(3))
print('horas dos blocos',A.blocos()); import glob; print(sorted(glob.glob('base/*.npy')))
