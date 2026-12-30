"""How much is left to gain? Floor = same method fed with 0-6 h forecasts (privileged: not available a day ahead)."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import arnes as A,numpy as np,json,warnings; warnings.simplefilter('ignore')
D=A.carrega(chaves=['T','obs','I_dew','I_cloud','I_ws','I_wd','I_gust','I_pres','I_rad','G_cape','G_cloud','Z_T','Z_RH','Z_C','Z_U','Z_V','Z_G','Z_PR','Z_X']); ex=json.load(open(A.R+'/explora/pontos.json'))['extras']; ix=lambda s:ex.index(s); c=slice(0,14)
def dew(t,rh): g=np.log(np.clip(rh,1,100)/100)+17.625*t/(243.04+t); return 243.04*g/(17.625-g)
Z=D['Z_X'][c]; u,v=D['Z_U'][c,:,2],D['Z_V'][c,:,2]; f=lambda x:x[:,:,None,None].astype(np.float32)
D0=dict(T=D['Z_T'][c][:,:,None,:],obs=D['obs'],I_dew=f(dew(D['Z_T'][c,:,2],D['Z_RH'][c,:,2])),I_cloud=f(D['Z_C'][c,:,2]),I_ws=f(np.hypot(u,v)),I_wd=f(np.degrees(np.arctan2(-u,-v))%360),I_gust=f(D['Z_G'][c,:,2]),I_pres=f(D['Z_PR'][c,:,2]),I_rad=f(Z[:,:,ix('dwd_icon/direct_radiation')]+Z[:,:,ix('dwd_icon/diffuse_radiation')]),G_cape=f(Z[:,:,ix('ncep_gfs025/cape')]),G_cloud=f(D['Z_C'][c,:,1]))
X,N,mu=A.tabela_v3(D0); y=D['obs'][...,0]; al=y[...,None]-mu; P0=A.caminhada(X,al,passo=2); e0=al-P0
Pv=np.load('../dados/explora_v3.npy') if os.path.exists('../dados/explora_v3.npy') else np.load(A.R+'/explora_v3.npy'); muv=np.nanmean(D['T'],-1); ev=y[...,None]-muv-Pv
m=np.isfinite(e0[...,0])&np.isfinite(ev).all(-1); mae=lambda e:np.array([np.abs(e[i][m[i]]).mean() for i in range(14)])
print('cidade               lead0  lead1  lead2  lead3 | bruto0 bruto1'); T=np.stack([mae(e0[...,0]),*[mae(ev[...,l]) for l in range(3)],mae(al[...,0]),mae(y-muv[...,0])],1)
for i in range(14): print(f'{A.CID[i]:20}',*T[i].round(3))
print('media               ',*T.mean(0).round(3)); print('Brasil              ',*T[:4].mean(0).round(3)); np.save('../dados/explora_v3_lead0.npy',P0)
# variancia do residuo e quanto dela e lenta
for nome,sel in(('todas',range(14)),('Brasil',range(4))):
    print(nome,'var residuo lead0..3',[round(float(np.mean([np.var(e[i][m[i]]) for i in sel])),3) for e in(e0[...,0],ev[...,0],ev[...,1],ev[...,2])],'| correlacao erro lead1 x lead0',round(float(np.mean([np.corrcoef(ev[i,:,0][m[i]],e0[i,:,0][m[i]])[0,1] for i in sel])),3),'| lead3 x lead1',round(float(np.mean([np.corrcoef(ev[i,:,2][m[i]],ev[i,:,0][m[i]])[0,1] for i in sel])),3))
    ac=[round(float(np.nanmean([np.corrcoef(*[z[np.isfinite(ev[i,:-k,0])&np.isfinite(ev[i,k:,0])] for z in(ev[i,:-k,0],ev[i,k:,0])])[0,1] for i in sel])),3) for k in(1,3,6,12,24,48,72,168)]; print('  autocorrelacao do residuo lead1 em 1,3,6,12,24,48,72,168 h',ac)
    dm=np.stack([np.nanmean(ev[i,:,0][:731*24].reshape(-1,24),1) for i in sel]); print('  parte do residuo que e media do dia (var):',round(float(np.nanmean(np.nanvar(dm,1)/np.array([np.nanvar(ev[i,:,0]) for i in sel]))),3))
A.registra('s1_piso_lead0',tipo='descritivo',mae_lead0=float(T[:,0].mean()),mae_lead1=float(T[:,1].mean()),mae_lead0_br=float(T[:4,0].mean()),mae_lead1_br=float(T[:4,1].mean()))
