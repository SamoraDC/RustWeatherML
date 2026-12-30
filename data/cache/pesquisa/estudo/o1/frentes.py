"""H-O1 part 3: probability of a cold-front passage within the next 3/6/12 h and its hour. usage: frentes.py delta
Arms (same small trees, 3 seeds; and a ridge logistic as second method): clim = hour of day and season; mod = day-1 models; own = + own station up to t-delta; viz = + upstream stations; vizp = upstream stations from another day; obs = own + upstream without models.
Scored at Sao Paulo, Rio, Campinas (Sao Jose does not report at night: 63 % unknown state). Training from 2024-03, tests 2024-08..2026-01 in 2-month blocks."""
import sys; sys.path[:0]=['/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo','/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/o1']
from comum import *; from frente_def import *
from sklearn.linear_model import LogisticRegression,Ridge
import time
delta=int(sys.argv[1]); FRESCO=len(sys.argv)>2; SUF='_modelo0a6h' if FRESCO else ''; CC=[0,1,3]; JAN=[(-5,0),(1,3),(4,6),(7,12),(13,20)]; ON=['clim','mod','own','viz','vizp','obs']  # with a second argument the model fields are the 0-6 h series (privileged: they are not known at issue time; upper bound for fresh runs)
def leve(X,y,par,arv):  # one thread, a few tens of thousands of rows: too small to hold one of the shared training slots
    import lightgbm as lgb; return lgb.train({**A.GBDT,**par,'num_threads':1},lgb.Dataset(X,y),arv)
def rede_f(D):
    cod,la,lo,al,ix=rede(); ex=[21,22,23]; p=json.load(open(f'{PD}/pontos.json')); O=np.concatenate([D['OBS_vizinhos'],D['OBS_todos'][ix],D['obs'][:4],D['OBS_todos'][ex]],0); la=np.r_[la,[p['lat'][i] for i in ex]]; lo=np.r_[lo,[p['lon'][i] for i in ex]]; al=np.r_[al,[np.nan]*3]; return O,la,lo,al
def atributos(D,delta):
    """X[4,n,k] at issue hour t, blocks"""
    n=D['obs'].shape[1]; so,es=A.sol(n,A.LAT[:4],A.LON[:4]); w=2*np.pi; C=np.stack([np.sin(so*w/24),np.cos(so*w/24),np.sin(es*w),np.cos(es*w)],-1); FI,dT3,_,f=indice(D['T'][:4,:,0,2],*uv(D['I_ws'][:4,:,0,0]/3.6,D['I_wd'][:4,:,0,0]),D['I_pres'][:4,:,0,0],D['T'][:4,:,1,2])
    t7=np.stack([(lambda x:x-mm(x))(D['T'][:4,:,0,m]-A.atras(D['T'][:4,:,0,m],3)) for m in range(7)]); m7=np.nanmean(t7,0); M=[maxw(FI,a,b) for a,b in JAN]+[minw(m7,a,b) for a,b in JAN[:4]]+[np.nanmean(np.stack([minw(x,1,12)<=-2 for x in t7]).astype(np.float32),0),maxw(f[2],1,12),maxw(f[1],1,12)]
    # hour of the model front inside t-6..t+18
    L=np.stack([adiante(FI,i) if i>=0 else A.atras(FI,-i) for i in range(-6,19)]); hm=np.where(np.isfinite(L).all(0),np.argmax(np.nan_to_num(L,nan=-99),0)-6,np.nan); L7=np.stack([adiante(m7,i) if i>=0 else A.atras(m7,-i) for i in range(-6,19)]); h7=np.where(np.isfinite(L7).all(0),np.argmin(np.nan_to_num(L7,nan=99),0)-6,np.nan)
    O,la,lo,al=rede_f(D); T=O[...,0]; p=pressao_fixa(O[...,5],T,al); u,v=uv(O[...,2],O[...,3]); FIo,d3,dv,dp=indice_agora(T,u,v,p); an=lambda x:x-mm(x); aT=an(T); a7=an(np.nanmean(D['T'][:4,:,0],-1)); lag=lambda x:A.atras(x,delta); r3=maxw(FIo,-2,0); r12=maxw(FIo,-11,0); d3,dv,dp=preenche(d3),preenche(dv),preenche(dp); own=[]; V=[]
    q=preenche(aT[69:73]-a7); own=[r3[69:73],r12[69:73],d3[69:73],dv[69:73],dp[69:73],q,q-A.atras(q,3),preenche(an(p[69:73]-D['I_pres'][:4,:,0,0])),preenche(v[69:73])]; own=np.stack([lag(x) for x in own],-1)
    for c in range(4):
        d=dist(A.LAT[c],A.LON[c],la,lo); b=rumo(A.LAT[c],A.LON[c],la,lo); s=(b>=157.5)&(b<292.5)&(np.arange(len(la))!=69+c); qq=preenche(aT)-a7[c][None]; cols=[]; mean=lambda x,i:np.nanmean(x[i],0) if i.any() else np.full(n,np.nan)
        for a_,b_ in((0,100),(100,250),(250,700)): i=s&(d>=a_)&(d<b_); cols+=[mean(r3,i),mean(qq,i)]+([mean(dv,i)] if b_>100 else [])
        i=s&(d<250); cols+=[mean(dp,i),mean((v>=1.5).astype(np.float32),i)]; V.append(np.stack(cols,-1))
    V=lag(np.stack(V).astype(np.float32)); return dict(clim=C.astype(np.float32),mod=np.stack(M,-1).astype(np.float32),own=own.astype(np.float32),viz=V,hora=np.stack([hm,h7],-1).astype(np.float32))
def junta(B,arm,VP): return np.concatenate({'clim':[B['clim']],'mod':[B['clim'],B['mod']],'own':[B['clim'],B['mod'],B['own']],'viz':[B['clim'],B['mod'],B['own'],B['viz']],'vizp':[B['clim'],B['mod'],B['own'],VP],'obs':[B['clim'],B['own'],B['viz']]}[arm],-1)
if __name__=='__main__':
    D=dados(viz=True); ti=time.time(); S={k:x[:,2000:6200] for k,x in D.items() if k!='BASE'}
    def ft(d): B=atributos(d,delta); Z=np.concatenate([B[k] for k in B],-1); o=np.full((4,Z.shape[1],1,Z.shape[-1]),np.nan,np.float32); o[:,24:,0]=Z[:,:-24]; return o
    if FRESCO:
        Z={k:np.load(f'{PD}/{k}.npy',mmap_mode='r')[:4] for k in('Z_T','Z_U','Z_V','Z_PR')}; u,v=np.array(Z['Z_U'][:,:,2]),np.array(Z['Z_V'][:,:,2]); r3=lambda x:np.repeat(np.array(x)[:,:,None],3,2)
        T=D['T'].copy(); T[:4]=r3(Z['Z_T']); D['T']=T
        for k,x in(('I_ws',np.hypot(u,v)*3.6),('I_wd',np.degrees(np.arctan2(-u,-v))%360),('I_pres',np.array(Z['Z_PR'][:,:,2]))): y=D[k].copy(); y[:4]=r3(x[...,None]); D[k]=y
        print('campos 0-6 h (privilegiados)',flush=True)
    else: print('causal',A.testa_causal(ft,S,t0=2605),flush=True)
    FI,dT3,dT1,_,E=verdade(D); B=atributos(D,delta); VP=A.permuta_dias(B['viz'],5); n=FI.shape[1]; ev=np.zeros((4,n)); [ev[c].__setitem__(E[c],1) for c in range(4)]; un=np.isnan(FI).astype(float); cum=lambda x:np.pad(np.cumsum(x,1),((0,0),(1,0)))
    def rot(k):  # label: passage in (t,t+k]
        ce,cu=cum(ev),cum(un); t=np.arange(n); b=np.minimum(t+k+1,n); y=np.where(ce[:,b]-ce[:,t+1]>0,1.,np.where(cu[:,b]-cu[:,t+1]>0,np.nan,0.)); y[:,n-k-24:]=np.nan; return y
    BF=A.blocos((2024,8,1),(2026,2,1)); R={}; PR={}; par=dict(objective='binary',num_leaves=7,learning_rate=.03,min_data_in_leaf=200,lambda_l2=10.,feature_fraction=.5); tt=np.arange(n)[None].repeat(4,0); cid=np.arange(4)[:,None].repeat(n,1)
    for k in(3,6,12):
        y=rot(k); 
        for arm in ON:
            X=junta(B,arm,VP); pa,pl=np.full((4,n),np.nan),np.full((4,n),np.nan)
            for a,b in BF:
                tr=np.isfinite(y)&(tt>=28*24)&(tt+k+24<a-A.EMBARGO)&np.isin(cid,CC); te=(tt>=a)&(tt<b)&np.isin(cid,CC); q=0
                for s in(1,2,3): q=q+leve(X[tr],y[tr],dict(par,seed=s),200).predict(X[te],num_threads=1)/3
                pa[te]=q; mu,sd=np.nanmean(X[tr],0),np.nanstd(X[tr],0)+1e-6; z=lambda x:np.clip(np.nan_to_num((x-mu)/sd),-5,5); pl[te]=LogisticRegression(C=.01,max_iter=500).fit(z(X[tr]),y[tr]).predict_proba(z(X[te]))[:,1]
            PR[arm,k,'arv'],PR[arm,k,'log']=pa,pl
        for me in('arv','log'):
            bs={arm:np.where(np.isfinite(y),(PR[arm,k,me]-y)**2,np.nan)[CC][:,BF[0][0]:] for arm in ON}; r={arm:float(np.nanmean(np.nanmean(x,1))) for arm,x in bs.items()}; print(f'k={k} {me} frequencia {np.nanmean(y[CC][:,BF[0][0]:]):.4f} Brier',{a_:round(x,5) for a_,x in r.items()},flush=True)
            for x,z_ in(('mod','clim'),('own','mod'),('viz','own'),('vizp','own'),('viz','mod'),('obs','mod')): g=A.ganho(bs[z_],bs[x]); R[f'{x}_vs_{z_}_{k}h_{me}']=g; print(f'   {x} contra {z_}: {curto(g)} p={g["p"]}',g['por_cidade']); A.registra(f'o1_frente_{x}_vs_{z_}_{k}h_{me}_d{delta}{SUF}',tipo='H-O1',metrica='Brier',ganho=g['ganho'],ic=g['ic95'],p=g['p'],cidades=g['cidades_melhoram'],blocos=g['blocos_melhoram'])
    # reliability of the best arm and the hour of the passage
    np.savez(f'{AQ}/frente_prob_d{delta}{SUF}.npz',**{f'{a_}_{k}_{m}':x.astype(np.float32) for (a_,k,m),x in PR.items()})
    y=rot(12); H1={'mod':[B['mod'],B['hora'],B['clim'][...,:2]],'own':[B['mod'],B['hora'],B['clim'][...,:2],B['own']],'viz':[B['mod'],B['hora'],B['clim'][...,:2],B['own'],B['viz']],'vizp':[B['mod'],B['hora'],B['clim'][...,:2],B['own'],VP]}; prox=np.full((4,n),np.nan)
    for c in range(4):
        for h in E[c][::-1]: prox[c,max(0,h-12):h]=h-np.arange(max(0,h-12),h)
    TE={}; tr0=np.isfinite(prox)&np.isin(cid,CC)
    for arm,L in {'media':None,**H1}.items():
        o=np.full((4,n),np.nan)
        for a,b in BF:
            tr=tr0&(tt>=28*24)&(tt+36<a-A.EMBARGO); te=tr0&(tt>=a)&(tt<b)
            if L is None: o[te]=np.median(prox[tr]); continue
            X=np.concatenate(L,-1); mu,sd=np.nanmean(X[tr],0),np.nanstd(X[tr],0)+1e-6; z=lambda x:np.clip(np.nan_to_num((x-mu)/sd),-4,4); o[te]=np.clip(Ridge(alpha=300.).fit(z(X[tr]),prox[tr]).predict(z(X[te])),1,12)
        TE[arm]=np.abs(o-prox)
    hm=B['hora'][...,0]; ok=np.isfinite(TE['viz']); print('hora da passagem (sabendo que ocorre em 12 h), eventos no teste:',int((ev[CC][:,BF[0][0]:]).sum()),'| erro absoluto medio em h:',{a_:round(float(np.nanmean(x[ok])),3) for a_,x in TE.items()},'| ICON cru (hora do maior indice)',round(float(np.nanmean(np.abs(np.clip(hm,1,12)-prox)[ok])),3))
    for h1,h2 in((1,3),(4,6),(7,12)): s=ok&(prox>=h1)&(prox<=h2); print(f'   passagem dali a {h1}-{h2} h:',{a_:round(float(np.nanmean(x[s])),2) for a_,x in TE.items()})
    for x,z_ in(('own','mod'),('viz','own'),('vizp','own')): g=A.ganho(TE[z_][CC][:,BF[0][0]:],TE[x][CC][:,BF[0][0]:]); R[f'hora_{x}_vs_{z_}']=g; print('   hora:',x,'contra',z_,curto(g),'p',g['p']); A.registra(f'o1_frente_hora_{x}_vs_{z_}_d{delta}{SUF}',tipo='H-O1',metrica='erro da hora',ganho=g['ganho'],ic=g['ic95'],p=g['p'])
    json.dump(R,open(f'{AQ}/res_frentes_d{delta}{SUF}.json','w'),default=float); print('fim',f'{time.time()-ti:.0f}s')
