"""H-L1 analysis: students against the pooled model with observed labels (same learner, same 3 seeds) and the bias-variance accounting."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/l1')
from comum import *
y=np.load(f'{AQ}/arr/y.npy')[...,None]; S=(1,2,3); R={}; ab=lambda P:np.abs(y-P)
def ler(p):
    f=[f'{AQ}/arr/{p}_s{s}.npy' for s in S]; return janela(np.mean([np.load(x) for x in f],0)) if all(map(os.path.exists,f)) else None
for v in('v3','agn'):
    b0=ler(f'aluno_real_pool_0_{v}')
    if b0 is None: continue
    lg=janela(np.load(f'{EST}/base/{v}_visto.npy')); R[f'xgb_contra_lgb_{v}']=compara(f'HL1_xgboost_contra_lightgbm_{v}',ab(lg),ab(b0),'H-L1 referencia')
    for var in('real','falso'):
        for br in('pool_0.5','pool_1','reg_0','reg_0.5','reg_1','cid_0','cid_0.5','cid_1'):
            p=ler(f'aluno_{var}_{br}_{v}')
            if p is None: continue
            R[f'{var}_{br}_{v}']=compara(f'HL1_{var}_{br}_{v}',ab(b0),ab(p),'H-L1' if var=='real' else 'H-L1 controle')
            if br[:3] in('reg','cid') and not br.endswith('_0'): h=ler(f'aluno_{var}_{br[:3]}_0_{v}'); R[f'{var}_{br}_{v}_contra_duro']=compara(f'HL1_{var}_{br}_{v}_contra_mesma_regiao_rotulo_observado',ab(h),ab(p),'H-L1')
# ---- accounting: how much of the label variance is noise a teacher can remove, and how much does the sampling variance cost?
from scipy import stats
for v in('v3','agn'):
    fs=[f'{AQ}/arr/mestre_real_{v}_s{s}_b5.npy' for s in S]
    if not all(map(os.path.exists,fs)): continue
    b=np.load(f'{AQ}/arr/b_{v}.npy'); r=y-b; p=np.load(f'{EST}/base/{v}_visto.npy')-b; t=np.load(fs[0]).reshape(r.shape); a,e=B[0][0],B[-1][0]-A.EMBARGO; sl=slice(a,e//24*24); r,p,t=r[:,sl][:,::2],p[:,sl][:,::2],t[:,sl][:,::2]; ok=np.isfinite(r)&np.isfinite(p)&np.isfinite(t); r,p,t=(np.where(ok,x,np.nan) for x in(r,p,t))
    for l in range(3):
        H,T,D=r[...,l]-p[...,l],t[...,l]-p[...,l],r[...,l]-t[...,l]; vh,vt,vd=np.nanvar(H),np.nanvar(T),np.nanvar(D); dia=lambda x:np.nanmean(x.reshape(x.shape[0],-1,12),2); sema=lambda x:np.nanmean(x[:,:x.shape[1]//84*84].reshape(x.shape[0],-1,84),2); glob=lambda x:np.nanmean(sema(x),0)
        ac=lambda x,k:float(np.nanmean((x[:,k:]-np.nanmean(x))*(x[:,:-k]-np.nanmean(x)))/np.nanvar(x))
        q=dict(var_rotulo_observado=vh,var_rotulo_mestre=vt,var_erro_mestre=vd,mae_mestre=float(np.nanmean(np.abs(D))),razao_hora=vt/vh,razao_media_diaria=np.nanvar(dia(T))/np.nanvar(dia(H)),razao_media_semanal=np.nanvar(sema(T))/np.nanvar(sema(H)),razao_semanal_todas_cidades=np.nanvar(glob(T))/np.nanvar(glob(H)),ac2h_obs=ac(H,1),ac2h_erro_mestre=ac(D,1),ac24h_erro_mestre=ac(D,12)); q={k:round(float(x),4) for k,x in q.items()}; R[f'ruido_{v}_lead{l+1}']=q; print('noise account',v,'lead',l+1,q)
h0=[janela(np.load(f'{AQ}/arr/metade0_v3_s{s}.npy')) for s in S if os.path.exists(f'{AQ}/arr/metade0_v3_s{s}.npy')]; h1=[janela(np.load(f'{AQ}/arr/metade1_v3_s{s}.npy')) for s in S if os.path.exists(f'{AQ}/arr/metade1_v3_s{s}.npy')]
if len(h0)==3 and len(h1)==3:
    c=janela(np.mean([np.load(f'{AQ}/arr/metadetudo_v3_s{s}.npy') for s in S],0)) if os.path.exists(f'{AQ}/arr/metadetudo_v3_s3.npy') else ler('aluno_real_pool_0_v3'); f0,f1=np.mean(h0,0),np.mean(h1,0); d2=np.nanmean((f0-f1)**2,(0,1)); mse=np.nanmean((y-c)**2,(0,1)); m2=.5*(np.nanmean((y-f0)**2,(0,1))+np.nanmean((y-f1)**2,(0,1))); la=.5*(ab(f0)+ab(f1))
    R['metades']=dict(var_amostral_n2=(d2/2).round(4).tolist(),mse_n2=m2.round(4).tolist(),mse_n=mse.round(4).tolist(),parcela_var_n2=(d2/2/m2).round(4).tolist()); print('halves: sampling variance at n/2',R['metades']); R['aprendizado']=compara('HL1_curva_de_aprendizado_metade_contra_tudo',la,ab(c),'H-L1 diagnostico')
json.dump(R,open(f'{AQ}/mestre.json','w'),indent=1)
