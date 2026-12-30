"""H-L1: teacher that sees the target hour -> student. usage: a2_mestre.py stage features seed [variant]
stage 'mestre': cross-fitted teacher labels for the training rows of every walk-forward block.
   teacher inputs = student inputs + privileged data of the target hour; folds = blocks of 4 whole weeks dealt to 5 folds, rows within 7 days of a held-out block are not used to train that fold's teacher;
   only rows known at the training cut (hour < a-7d) enter, so labels are as honest as the walk-forward itself.
   variant 'real' = true privileged data; 'falso' = control, whole days of privileged data shuffled inside city and month (cycle kept, weather destroyed).
stage 'aluno': students. target = alpha*teacher + (1-alpha)*observation.
   arms: pool (one model), reg (Brazil / rest), cid (one per city); alpha 0 (hard labels), 0.5, 1."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/l1')
from comum import *
est,v,s=sys.argv[1],sys.argv[2],int(sys.argv[3]); var=sys.argv[4] if len(sys.argv)>4 else 'real'; K=5; SEM=4
REG={'pool':None,'reg':[[0,1,2,3],list(range(4,14))],'cid':[[c] for c in range(14)]}
def privilegio(y,b,falso=False):
    """[c,h,l,k] what nobody can know at issue: observations of the target hour, the 0-6 h forecasts for it, and this lead's errors in the hours around it"""
    D=A.carrega(chaves=['T','obs','I_dew','I_cloud','I_ws','I_wd','I_pres','Z_T','Z_RH','Z_C','Z_U','Z_V','Z_PR']); o=D['obs']; mu=np.nanmean(D['T'],-1); nc,n,nl=mu.shape; m=lambda k:np.nanmean(D[k][:14],-1); F=[]; N=[]
    r=np.radians(o[...,3]); u,w=-o[...,2]*np.sin(r),-o[...,2]*np.cos(r); zt=D['Z_T'][:14]; zm={k:m(k) for k in('Z_T','Z_RH','Z_C','Z_U','Z_V','Z_PR')}; e=y-b
    for l in range(nl):
        f=[]; ad=lambda nome,x:(f.append(np.asarray(x,np.float32)),N.append(nome) if l==0 else None)
        ad('o_dew_rel',o[...,1]-mu[:,:,l]); ad('o_dew_err',o[...,1]-D['I_dew'][:,:,l,0]); ad('o_ws',o[...,2]); ad('o_u',u); ad('o_v',w); ad('o_pres_err',o[...,5]-D['I_pres'][:,:,l,0]); ad('o_cloud',o[...,9]); ad('o_cloud_err',o[...,9]-D['I_cloud'][:,:,l,0]/np.nanmax(D['I_cloud'])*np.nanmax(o[...,9])); ad('o_rain',o[...,6]); ad('o_ws_err',o[...,2]-D['I_ws'][:,:,l,0]/3.6)
        for j in range(7): ad(f'z_t{j}',zt[...,j]-b[:,:,l])
        ad('z_tm',zm['Z_T']-b[:,:,l]); ad('z_rh',zm['Z_RH']); ad('z_c',zm['Z_C']); ad('z_u',zm['Z_U']); ad('z_v',zm['Z_V']); ad('z_pr_dif',zm['Z_PR']-D['I_pres'][:,:,l,0])
        for k in(1,2,3,6,12,24):
            ant=A.atras(e[:,:,l],k); dep=np.full_like(ant,np.nan); dep[:,:n-k]=e[:,k:,l]; ad(f'e_m{k}',ant); ad(f'e_p{k}',dep)
        F.append(np.stack(f,-1))
    P=np.stack(F,2); return (A.permuta_dias(P,semente=11) if falso else P),N
X,N,b,y=tabela(v); al=(y-b).astype(np.float32); nc,n,nl,k=X.shape; h,c,base=linhas(nc,n,nl,al.reshape(-1)); sem=h//168; dobra=(sem//SEM)%K
if est=='mestre':
    Pv,NP=privilegio(y,b,var=='falso'); Z=np.concatenate([X,Pv],-1).reshape(-1,k+Pv.shape[-1]); del X,Pv; ya=al.reshape(-1); par=dict(seed=100+s); S=[]
    vg=A.vaga('gpu'); vg.__enter__()
    for ib,(a,_) in enumerate(B):
        t=time.time(); f=f'{AQ}/arr/mestre_{var}_{v}_s{s}_b{ib}.npy'
        if os.path.exists(f): continue
        ok=base&(h<a-A.EMBARGO); R=np.full(len(ya),np.nan,np.float32)
        if True:
          for q in range(K):
            fora=dobra==q; perto=np.zeros(n+400*24,bool); hh=np.flatnonzero(((np.arange(n)//168//SEM)%K)==q)
            for d in(-A.EMBARGO,0,A.EMBARGO): perto[np.clip(hh+d,0,n-1)]=True
            tr=ok&~perto[h]; m=treina_gpu(Z,ya,tr,par,300); s_=ok&fora; R[s_]=m.predict(Z[s_],num_threads=A.GBDT['num_threads'])
        np.save(f,R); ok&=np.isfinite(R); r=ya[ok]; tt=R[ok]; S.append((float(np.mean(np.abs(r-tt))),float(1-np.mean((r-tt)**2)/np.var(r)))); print(f'teacher {var} {v} s{s} block {ib}: cross-fitted MAE {S[-1][0]:.3f} R2 {S[-1][1]:.3f} rows {ok.sum()} train/fold {tr.sum()} {time.time()-t:.0f}s',flush=True)
        if ib==0: q=m.m.get_score(importance_type='total_gain'); g=np.array([q.get(f'f{j}',0.) for j in range(Z.shape[1])]); g=g/g.sum(); i=np.argsort(-g)[:12]; nn=N+NP; print('   top inputs',[(nn[j],round(float(g[j]),3)) for j in i],flush=True)
    vg.__exit__(None,None,None)
else:
    T=[np.load(f'{AQ}/arr/mestre_{var}_{v}_s{s}_b{ib}.npy') for ib in range(len(B))]; ya=al.reshape(-1)
    for br in sys.argv[5].split(','):
        reg,alfa=br.split('_'); alfa=float(alfa); f=f'{AQ}/arr/aluno_{var}_{br}_{v}_s{s}.npy'; t=time.time()
        if os.path.exists(f): continue
        P=anda(X,al,dict(seed=s),500,alvo_treino=(None if alfa==0 else (lambda ib:alfa*T[ib]+(1-alfa)*ya)),grupos=REG[reg],treinador=treina_gpu)+b; np.save(f,P.astype(np.float32)); print(var,br,v,s,'MAE',np.nanmean(np.abs(y-P),(0,1)).round(4),f'{time.time()-t:.0f}s',flush=True)
