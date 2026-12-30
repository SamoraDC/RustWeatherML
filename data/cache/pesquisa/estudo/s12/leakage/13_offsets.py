"""Leakage lens, 13 (saved forecasts only). (a) Does the gain at the cities grow with the share of the base that comes from runs younger than the rule? gain by hours after 00/06/12/18 UTC. A look-ahead that favoured the new model would make the gain rise with that share.
(b) station memory (C2) and learned network against unseen trees at the 14 cities, true leads 1-3, clean hours and all hours; (c) selection across regions: best variant on four folds judged on the fifth; (d) weight of the blend: is one half a lucky pick?"""
import sys,os; H='/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo'; os.chdir(H); sys.path[:0]=[H,H+'/s8']; import arnes as A,piscina as Q,dados_ma as D,numpy as np,warnings; warnings.simplefilter('ignore'); f3=lambda r:f"{r['ganho']:+.2f}% [{r['ic'][0]:+.2f}; {r['ic'][1]:+.2f}]"
y=np.load('s5/cid_temp.npz')['y'][...,None]; hr=np.arange(y.shape[1]); te=hr>=A.hora(2025,2,1); L=lambda f:np.load(f)['m']; v3=np.load('base/v3_visto.npy'); fora=np.load('base/agn_fora.npy'); raw=L('s8/cid_cru_temp_lead_visto_s1.npz'); c5=L('s8/cid_cru_temp_base_s1.npz'); fil=np.mean([L(f's8/cid_temp_base_s{q}.npz') for q in(1,2,3)],0); sem=L('s8/cid_temp_sem_aprendiz_s1.npz'); fs1=L('s8/cid_temp_base_s1.npz'); flv=L('s8/cid_temp_lead_visto_s1.npz')
def G(P,R,k,cid=None,lead=None):
    e=lambda x:np.where(k[None,:,None],np.abs(y-x),np.nan); p,q=e(P),e(R); ok=np.isfinite(p)&np.isfinite(q); 
    if lead is not None: ok=ok&(np.arange(3)==lead)
    return A.ganho_t(np.where(ok,p,np.nan),np.where(ok,q,np.nan),**({} if cid is None else dict(cid=cid)))
share=[0.,.024,.063,.143,.286,.452]; print('(a) hours after 00/06/12/18 UTC and share of younger runs in the base:',list(zip(range(6),share)))
for n,P,R in(('C4 v3 -> raw seen',v3,raw),('C4 v3 -> blend',v3,.5*raw+.5*v3),('C5 v3 -> raw never seen',v3,c5),('   unseen trees -> raw never seen',fora,c5),('   unseen trees -> filter never seen',fora,fil)):
    g=[G(P,R,te&(hr%6==q)) for q in range(6)]; m=np.array([a['ganho'] for a in g]); print(f'{n:36}',' '.join(f'{a:+.2f}' for a in m),f'| correlation with the share {np.corrcoef(m,share)[0,1]:+.2f}')
print('(b)')
for n,P,R in(('without -> with memory (filter, s1)',sem,fs1),('unseen trees -> raw never seen',fora,c5),('unseen trees -> filter never seen',fora,fil),('v3 -> filter seen, knows the lead',v3,flv)):
    for g,k in(('all hours',te),('clean hours',te&(hr%6==0))): print(f"{n:36} {g:12} all leads {f3(G(P,R,k))} | days 1/2/3 "+' / '.join(f3(G(P,R,k,lead=l)) for l in range(3)))
print('(c)'); J=Q.info(); U=np.flatnonzero(J['usa']); F,cel=D.folds(U); z=np.load('s8/p_temp_base_s1.npz'); Y,M,ey=z['Y'],z['M'],float(z['ey']); V={'base 600':z['P'][...,0]*ey,'longo 1800':np.load('s8/p_temp_longo_s1.npz')['P'][...,0]*ey}
for n in('sum','rates','mae'): V[n]=np.load(f's11/pool_temp_{n}_s1.npz')['P'][...,0]*ey
q=np.load('s8/abl_temp_meia_s1.npz'); V.update({k:q[k][...,0]*ey for k in q.files})
for n in('linear','grande','duas'): V[n]=np.load(f's8/abl_temp_{n}_s1.npz')[n][...,0]*ey
arv=np.load('s8/arvl1_temp_s1.npy'); S={n:np.where(M,np.abs(Y-p),np.nan) for n,p in V.items()}; Ea=np.where(M,np.abs(Y-arv),np.nan)
for k,(tr,t_) in enumerate(F): o=np.setdiff1d(np.arange(len(U)),t_); mean=lambda e,i:np.nanmean(e[i]); b=min(S,key=lambda n:mean(S[n],o)); w=min(S,key=lambda n:mean(S[n],t_)); print(f'fold {k}: best on the other four: {b}; here it gains {100*(1-mean(S[b],t_)/mean(Ea,t_)):+.2f}% over the trees, the best here is {w} {100*(1-mean(S[w],t_)/mean(Ea,t_)):+.2f}%, the first version tried {100*(1-mean(S["base 600"],t_)/mean(Ea,t_)):+.2f}%')
print('(d) blend weight of the new model -> gain over v3:',{w:round(G(v3,w*raw+(1-w)*v3,te)['ganho'],2) for w in(0.,.2,.3,.4,.5,.6,.7,.8,1.)})
for h_,nm in((te&(hr<A.hora(2025,8,1)),'Feb-Jul 2025'),(te&(hr>=A.hora(2025,8,1)),'Aug 2025-Jan 2026')): d={w:round(G(v3,w*raw+(1-w)*v3,h_)['ganho'],2) for w in(.3,.4,.5,.6,.7)}; print('   ',nm,d)
