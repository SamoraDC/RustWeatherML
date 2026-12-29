import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/i1')
from medidas import *; import json
F=base('v3_visto'); y=np.load(f'{A.R}/explora/obs.npy')[...,0][...,None]; r=y-F; te=slice(T0,FIM); rt=r[:,te]; J=json.load(open(f'{DIR}/bracos_CD.json')); N=['lead','hour_sin','hour_cos','hour_sin2','hour_cos2','solar_hour','season_sin','season_cos','spread','range','jump','jump_abs','jump_std','cloud','gfs_cloud','cloud_gap','rad','rad_6h','ws','gust','gap','cape','dt24','dt3','dev_t','err1','err7','err30','err_hour']; im=np.array(J['imp']); im=100*im/im.sum(); print('importance %',{N[i]:round(float(im[i]),1) for i in np.argsort(-im)})
qa,qc=np.load(f'{DIR}/q_A.npy'),np.load(f'{DIR}/q_C1.npy')
def melhor(q):
    """hindsight: single width factor that minimises the 80 % score (only to separate level from shape)"""
    m=q[...,I50:I50+1]; L=[(porcidade(is_(rt,(m+(q-m)*f)[...,I10],(m+(q-m)*f)[...,I90],.2)),f) for f in np.arange(.8,1.11,.05)]; return min(L)
print('best single width factor in hindsight (score, factor): A',melhor(qa),' C1',melhor(qc))
fa,fc=melhor(qa)[1],melhor(qc)[1]; g=lambda q,f:is_(rt,(q[...,I50:I50+1]+(q-q[...,I50:I50+1])*f)[...,I10],(q[...,I50:I50+1]+(q-q[...,I50:I50+1])*f)[...,I90],.2); z=A.ganho(g(qa,fa),g(qc,fc)); print('gain C1 vs A after giving BOTH the best level in hindsight',z['ganho'],z['ic95'])
# only the last 6 months of residuals for A (less drift, fewer data)
S=np.load(f'{DIR}/s_C_seeds.npy'); 
for sd in range(3):
    q=np.zeros(rt.shape+(len(PS),),np.float32)
    for a,b in BL:
        Q=np.load(f'{DIR}/Qz_{a}_{sd+1}.npy'); cel=celulas(); q[:,a-T0:b-T0]=aplica(Q,cel[:,a:b],np.maximum(S[sd][:,a-T0:b-T0],.15))
    z=A.ganho(is_(rt,qa[...,I10],qa[...,I90],.2),is_(rt,q[...,I10],q[...,I90],.2)); print('single seed',sd+1,'C vs A IS80',z['ganho'],z['ic95'])
# is the size of the error really predicted? rank correlation of s with |r| inside city x lead x solar block
from scipy.stats import spearmanr
s=S.mean(0); cel=celulas()[:,te]; ab=np.abs(rt); R=[]; RB=[]; sp=np.load(f'{DIR}/X_v3.npy',mmap_mode='r')[:,te,:,8]
for c in range(14):
    for l in range(3):
        for b in range(8):
            m=(cel[c]==b)&np.isfinite(ab[c,:,l]); R.append(spearmanr(s[c,m,l],ab[c,m,l])[0]); RB.append(spearmanr(sp[c,m,l],ab[c,m,l])[0])
print('rank corr of |r| inside city x lead x block: scale model',round(float(np.nanmean(R)),3),'| model spread alone',round(float(np.nanmean(RB)),3))
