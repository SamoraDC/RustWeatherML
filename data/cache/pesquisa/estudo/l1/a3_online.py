"""H-L2: online aggregation of 11 experts (7 models after their own shrunk recent error, raw mean, anchor, v3, agnostic) against the plain average of v3 and agnostic and the best single one."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/l1')
from comum import *
import online
H0=A.hora(2024,8,1); NOMES=['c_'+m for m in A.M7]+['media','ancora','v3','agn']
def peritos(v3=None,agn_=None,tabs=None):
    Xa,Na,ba,y=tabs[1] if tabs else tabela('agn'); mu=(tabs[0] if tabs else tabela('v3'))[2]; fc=ba[...,None]+Xa[...,[Na.index('dc_'+m) for m in A.M7]]; v3=np.load(f'{EST}/base/v3_visto.npy') if v3 is None else v3; agn_=np.load(f'{EST}/base/agn_visto.npy') if agn_ is None else agn_
    return np.concatenate([fc,mu[...,None],ba[...,None],v3[...,None],agn_[...,None]],-1).astype(np.float64),y
def empilha(E,y,B=B):
    """fixed competitor: convex weights fitted by least squares on the experts' own out-of-sample past (2024-08 .. a-7d), all cities together, one vector per lead"""
    from scipy.optimize import nnls
    nc,n,nl,K=E.shape; P=np.full((nc,n,nl),np.nan); G=np.where(np.isfinite(E),E,E[...,8:9]); W=[]
    for a,b in B:
        for l in range(nl):
            Q=G[:,H0:a-A.EMBARGO,l].reshape(-1,K); t=y[:,H0:a-A.EMBARGO,0].reshape(-1); ok=np.isfinite(t)&np.isfinite(Q).all(1); m=Q[ok].mean(1,keepdims=True); M=np.concatenate([Q[ok]-m,1e4*np.ones((1,K))]); w,_=nnls(M,np.append(t[ok]-m[:,0],1e4)); w/=w.sum(); P[:,a:b,l]=G[:,a:b,l]@w; W.append(w)
    return P,np.array(W).reshape(len(B),nl,K)
if __name__=='__main__':
    E,y=peritos(); nc,n,nl,K=E.shape; t=time.time()
    # causality: destroy the future of truth and experts, forecasts issued before must not change
    S={'obs':y[:4,H0:H0+4000].astype(np.float32),'E':E[:4,H0:H0+4000].astype(np.float32)}
    for k,(m,p,l) in online.VAR.items(): A.testa_causal(lambda d:online.agrega(d['E'].astype(np.float64),d['obs'][...,0].astype(np.float64),0,m,p,l)[0][...,None],S)
    print('causal ok (6 aggregators)')
    L=lambda P:np.abs(y-janela(P)); med=.5*(E[...,9]+E[...,10]); lm=L(med); R={}; P={'v3+agn':med}
    for i,k in enumerate(NOMES): P['so_'+k]=E[...,i]
    print('single experts, MAE C test year:',{k:round(float(np.nanmean(np.nanmean(L(E[...,i]),(1,2)))),4) for i,k in enumerate(NOMES)})
    for k in('v3','agn'): R['media2_contra_'+k]=compara('HL2_media2_contra_'+k,L(P['so_'+k]),lm,'H-L2')
    W={}
    for k,a in online.VAR.items(): P[k],W[k]=online.agrega(E,y[...,0].astype(np.float64),H0,*a); R[k]=compara('HL2_'+k+'_contra_media2',lm,L(P[k]),'H-L2')
    P['pilha'],wp=empilha(E,y); R['pilha']=compara('HL2_pilha_contra_media2',lm,L(P['pilha']),'H-L2'); print('stack weights per lead, last block',dict(zip(NOMES,wp[-1].round(2).T.tolist())))
    # controls: same weights on shuffled days; five useless experts added
    k='boa_pool'; Wp=A.permuta_dias(W[k],3); G=np.where(np.isfinite(E),E,0); Wp=np.where(np.isfinite(E),Wp,0); P['ctl_dias']=np.where(np.isfinite(P[k]),(Wp*G).sum(-1)/np.maximum(Wp.sum(-1),1e-9),np.nan); R['ctl_dias']=compara('HL2_controle_pesos_de_dias_trocados',lm,L(P['ctl_dias']),'H-L2 controle')
    rng=np.random.default_rng(0); En=np.concatenate([E,med[...,None]+rng.normal(0,1,E.shape[:3]+(5,))],-1); P['ctl_ruido']=online.agrega(En,y[...,0].astype(np.float64),H0,*online.VAR[k])[0]; R['ctl_ruido']=compara('HL2_controle_5_peritos_de_ruido',lm,L(P['ctl_ruido']),'H-L2 controle')
    # oracle: best fixed convex weights chosen on the test year itself = upper bound of any slow aggregation
    a,b=B[0][0],B[-1][1]; from scipy.optimize import nnls; G=np.where(np.isfinite(E),E,E[...,8:9]); O=np.full_like(med,np.nan)
    for l in range(nl):
        Q=G[:,a:b,l].reshape(-1,K); u=y[:,a:b,0].reshape(-1); ok=np.isfinite(u)&np.isfinite(Q).all(1); m=Q[ok].mean(1,keepdims=True); w,_=nnls(np.concatenate([Q[ok]-m,1e4*np.ones((1,K))]),np.append(u[ok]-m[:,0],1e4)); O[:,a:b,l]=G[:,a:b,l]@(w/w.sum()); print('oracle weights lead',l+1,dict(zip(NOMES,(w/w.sum()).round(2))))
    R['oraculo']=compara('HL2_oraculo_pesos_fixos_do_proprio_ano',lm,L(O),'H-L2 diagnostico')
    # regret curves: cumulative mean loss difference per month, mean over cities and leads (C); positive = method better than the average so far
    ms=[(2024+(7+i)//12,(7+i)%12+1) for i in range(19)]; ed=[A.hora(*m,1) for m in ms]; yy=y.astype(np.float64); cur={}
    for k in('boa_cid','boa_pool','mlpol_cid','mlpol_pool','boa30_cid','boa30_pool','so_v3','so_agn','so_ancora','so_media'):
        d=np.nanmean(np.abs(yy-med)-np.abs(yy-P[k]),(0,2)); cur[k]=[round(float(np.nansum(d[H0:e])/24),2) for e in ed[1:]]; print('regret',k,'gain against the average so far, C.day, by month since 2024-08:',cur[k])
    we={k:{q:dict(zip(NOMES,np.nanmean(W[k][:,ed[i]:ed[i+1]],(0,1,2)).round(3).tolist())) for q,i in(('2024-09',1),('2025-01',5),('2025-07',11),('2025-12',16))} for k in('boa_pool','boa_cid','mlpol_pool','boa30_pool')}
    for k,x in we.items(): print('mean weights',k,x)
    json.dump(dict(R=R,regret_C_dia=cur,meses=[f'{a}-{b:02d}' for a,b in ms[:-1]],pesos=we,pilha=wp.round(3).tolist()),open(f'{AQ}/online.json','w'),indent=1); np.savez_compressed(f'{AQ}/arr/online.npz',**{k:P[k].astype(np.float32) for k in('boa_cid','boa_pool','mlpol_cid','mlpol_pool','boa30_cid','boa30_pool','pilha')}); print(f'{time.time()-t:.0f}s')
