"""Leakage lens, 12: the follow-up that H-D1 asked for and never got. Temperatures of the 3/6-hourly models at the hours between native steps are rebuilt WITHOUT any run younger than the rule, then the saved raw networks (claim C5: cities never seen) are run again.
usage: 12_strict_inputs.py build | nets | trees
hold : x(h) = R(h) + [member - R](last native step), R = mean of the truly hourly models at the same lead (same information a user has at issue time)
older: 4-point rule of the provider, but the later knots are taken from the archive one lead older (pessimistic: mixes two runs 24 h apart); only days 1 and 2 (the day-4 archive is 80 % empty)
trees: v3 features on the 'hold' inputs, retrained walk-forward with base/gera.py settings (seed 1), to see whether v3 loses as much."""
from common import *; import time; t0=time.time(); f_='s12/leakage/strict_T.npz'; mode=sys.argv[1]; STEP={0:3,3:3,4:6,6:6}
if mode=='build':
    T=np.load(A.R+'/explora_ms/T.npy').astype(np.float64); n=T.shape[1]; h=np.arange(n); H1=T.copy(); O1=T.copy()
    for l in range(3):
        hourly=[1,2,5] if l==0 else [1,2]  # ARPEGE is 3-hourly in part of the archive beyond day 1
        R=np.nanmean(T[:,:,l][...,hourly],-1); st=dict(STEP) if l==0 else {**STEP,5:3}
        for m,p in st.items():
            a=h-h%p; x=(h%p)/p; mid=h%p!=0; hold=R+(T[:,a,l,m]-R[:,a]); H1[:,mid,l,m]=np.where(np.isfinite(T[:,mid,l,m]),hold[:,mid],np.nan)
            if l<2:
                b=np.minimum(a+p,n-1); c=np.minimum(a+2*p,n-1); q=np.maximum(a-p,0); A_,P_,B_,N_=T[:,a,l,m],T[:,q,l,m],T[:,b,l+1,m],T[:,c,l+1,m]; v=A_+x*(B_-P_)/2+x*x*(P_-2.5*A_+2*B_-N_/2)+x**3*(1.5*A_-1.5*B_+(N_-P_)/2); O1[:,mid,l,m]=np.where(np.isfinite(v),v,T[:,:,l,m])[:,mid]
    np.savez(f_,hold=H1.astype(np.float32),older=O1.astype(np.float32)); y=np.load(A.R+'/explora_ms/obs.npy')[...,0][...,None]; te=(h>=8784)&(h%6!=0)
    for n_,X in(('archive',T),('hold',H1),('older',O1)): print(n_,'MAE of the plain mean at the in-between hours, days 1-3',np.nanmean(np.abs(np.nanmean(X,-1)-y)[:,te],(0,1)).round(4),'at 00/06/12/18',np.nanmean(np.abs(np.nanmean(X,-1)-y)[:,(h>=8784)&(h%6==0)],(0,1)).round(4))
if mode=='nets':
    me,dp,ey,N,ix=scale('cru_temp'); C=np.load('s5/cid_cru_temp.npz'); nc=list(C['nomes']); jx=[nc.index(n) for n in N]; BL=A.blocos(meses=4); nets={a:net(f's8/mc_cru_temp_base_s1_{a}.pt')[0] for a,_ in BL}; S=np.load(f_); out={}
    for v in('archive','hold','older'):
        P=np.full((14,C['X'].shape[1],3),np.nan,np.float32)
        for l in range(3 if v!='older' else 2):
            Z,O=M2.cidades(l); Z=dict(Z); 
            if v!='archive': Z['T']=S[v][:,:,l]
            if v!='archive': D_=A.carrega('explora_ms',chaves=['I_dew']); td=D_['I_dew'][:,:,l,0]; t2=Z['T'][...,2]; RH=Z['RH'].copy(); RH[...,2]=100*np.exp(17.625*td/(243.04+td)-17.625*t2/(243.04+t2)); Z['RH']=RH
            X,n,m,esc,y=crua.atributos_crus('temp',Z,A.LAT,A.LON,O,24*(l+1)); nd=X.shape[1]//24; r=((y-m)/ey).reshape(14,nd,24); k=np.isfinite(r); Xn=norm(X[...,jx],me,dp).reshape(14,nd,24,-1)
            for a,b in BL: u,_=run(nets[a],Xn,np.nan_to_num(r).astype(np.float32),k.astype(np.float32),atraso=l+2,peso=1/3); P[:,a:b,l]=(m+ey*u.reshape(14,-1))[:,a:b]
            print(v,'lead',l+1,f'{time.time()-t0:.0f}s',flush=True)
        out[v]=P
    np.savez('s12/leakage/strict_nets.npz',**out)
if mode=='trees':
    B=A.blocos(meses=2); S=np.load(f_); D_=A.carrega(chaves=['T','obs','I_dew','I_cloud','I_ws','I_wd','I_gust','I_pres','I_rad','G_cape','G_cloud']); D_['T']=S['hold']; X,N_,b=A.tabela_v3(D_); y=D_['obs'][...,0][...,None]; import lightgbm as lgb; nc,n,nl,k=X.shape; Zf=X.reshape(-1,k); yy=(y-b).reshape(-1); hh=np.broadcast_to(np.arange(n)[None,:,None],(nc,n,nl)).reshape(-1); base=np.isfinite(yy)&(hh>=28*24)&(hh%2==0); fp='s12/leakage/v3_hold_s1.npy'; P=np.load(fp) if os.path.exists(fp) else np.full((nc,n,nl),np.nan,np.float32)
    for a,b_ in B:
        if np.isfinite(P[:,a:b_]).any(): continue
        q=base&(hh<a-A.EMBARGO); m=lgb.train({**A.GBDT,'seed':1,'num_threads':2},lgb.Dataset(Zf[q],yy[q]),500); s_=(hh>=a)&(hh<b_); P.reshape(-1)[s_]=m.predict(Zf[s_],num_threads=2)+b.reshape(-1)[s_]; np.save(fp,P); print((a,b_),int(q.sum()),f'{time.time()-t0:.0f}s',flush=True)
        if time.time()-t0>400: print('stopping, run again to continue'); break
