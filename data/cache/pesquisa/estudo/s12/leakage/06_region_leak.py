"""Leakage lens, 6: what does the pipeline know about a held-out region before it is scored?
usage: 06_region_leak.py scale | prior
scale: means, spreads and unit of the inputs come from ALL 541 stations (year 1), held-out ones included. Recomputed without the held-out region and its 150 km ring, then the saved networks are run again on the held-out stations.
prior: the filter version starts from a prior fitted on ALL 541 stations (three quarters of year 1). The prior is refitted without the held-out region and its ring, the 54 inputs are rebuilt with motor2.atributos for a third of the held-out stations, and the saved networks are run on them."""
from common import *; import time; t0=time.time(); F,cel=D.folds(U); mode=sys.argv[1]
def score(Y,Mk,P): e=np.where(Mk[:,a2:]>0,np.abs(Y[:,a2:]-P[:,a2:]),np.nan); return e
def pooled(ea,eb,c): W=ea.shape[1]//7; ok=np.isfinite(ea)&np.isfinite(eb); w=lambda x:np.where(ok,x,0.)[:,:W*7].reshape(len(x),W,-1).sum(2); return A.ganho_pool(w(ea),w(eb),c),float(ea[ok].mean()),float(eb[ok].mean())
if mode=='scale':
    for var in('cru_temp','temp'):
        d=dtab(var); s,h,y=(np.load(d+k+'.npy') for k in('s','h','y')); X=np.load(d+'X.npy',mmap_mode='r'); me,dp,ey,N,ix=scale(var); EA=[];EB=[];C=[]
        for k in range(5):
            tr,te=F[k]; keep=np.zeros(int(s.max())+1,bool); keep[U[tr]]=True; m1,d1,e1,_,_=scale(var,keep); sh=np.abs(m1-me)/dp; ra=d1/dp; b=np.nanargmax(sh); g=te[::2]; i=np.flatnonzero(np.isin(s,U[g])); Zr,Y,Mk=ma.denso(np.asarray(X[i])[:,ix],y[i],s[i],h[i],U[g],len(ix)); net_=net(f's8/m_{var}_base_s1_k{k}.pt')[0]; Pa=run(net_,norm(Zr,me,dp)*Mk[...,None],Y/ey,Mk)[0]*ey; Pb=run(net_,norm(Zr,m1,d1)*Mk[...,None],Y/e1,Mk)[0]*e1; EA.append(score(Y,Mk,Pa)); EB.append(score(Y,Mk,Pb)); C.append(cel[g]); print(f'{var} fold {k}: largest shift of a mean {np.nanmax(sh):.3f} spreads ({N[b]}), spread ratio {np.nanmin(ra):.3f}..{np.nanmax(ra):.3f}, unit {e1/ey:.4f} | MAE {np.nanmean(EA[-1]):.4f} -> {np.nanmean(EB[-1]):.4f}',f'{time.time()-t0:.0f}s',flush=True)
        r,a,b=pooled(np.concatenate(EA),np.concatenate(EB),np.concatenate(C)); print(f"{var}: scaler with -> without the held-out region: MAE {a:.4f} -> {b:.4f}, change {r['ganho']:+.3f}% {r['ic']} at {r['estacoes']} stations")
if mode=='prior':
    S=M.somas('temp'); lim=A0-A.EMBARGO; print('quarters that enter the prior end at hours',S['fim'][S['fim']<=lim],'limit',lim,flush=True); me,dp,ey,N,ix=scale('temp'); g0=M.prior(S,J['usa'],lim); R={k:[] for k in('fa','fb','ma','mb')}; C=[]; saved=np.load('s8/p_temp_base_s1.npz'); dmax=0.
    for k in range(5):
        tr,te=F[k]; keep=np.zeros(len(J['usa']),bool); keep[U[tr]]=True; g1=M.prior(S,keep,lim); print(f"fold {k}: prior from {keep.sum()} stations instead of {J['usa'].sum()}; largest change of a prior mean {np.max(np.abs(g1['b0']-g0['b0'])/np.sqrt(np.diag(g0['S0']))):.2f} prior spreads",flush=True); net_=net(f's8/m_temp_base_s1_k{k}.pt')[0]; g=te[::5]
        for b in np.array_split(g,max(1,len(g)//18)):
            st=U[b]; Z,O=M2.camada('explora_pool',st); out=[]
            for pr in(g0,g1): X,n,an,esc,sd,rv=M2.atributos('temp',Z,J['lat'][st],J['lon'][st],O,pr,24,0.); r=(O[...,0]-an)/esc; Zr,Y,Mk=rows(X[...,ix],r,b%20); P=run(net_,norm(Zr,me,dp)*Mk[...,None],Y/ey,Mk)[0]*ey; out.append((Y,Mk,P))
            q=saved['P'][b][...,0]*ey; ok=saved['M'][b]; dmax=max(dmax,float(np.abs(q-out[0][2][:,a2:])[ok].max())); [R[n_].append(score(Y,Mk,P)) for n_,(Y,Mk,P) in zip(('ma','mb'),out)]; [R[n_].append(score(Y,Mk,0*P)) for n_,(Y,Mk,P) in zip(('fa','fb'),out)]; C.append(cel[b])
        print(f'fold {k} done, saved forecasts reproduced to {dmax:.1e} C',f'{time.time()-t0:.0f}s',flush=True)
    C=np.concatenate(C); R={k:np.concatenate(v) for k,v in R.items()}
    for n_,a,b in(('filter alone',R['fa'],R['fb']),('master-apprentice on the filter',R['ma'],R['mb'])): r,x,y=pooled(a,b,C); print(f"{n_}: prior with -> without the held-out region: MAE {x:.4f} -> {y:.4f}, change {r['ganho']:+.3f}% {r['ic']} at {r['estacoes']} stations")
