"""H-I2: city never seen. Forecast agn_fora (1 seed); everything fitted on the OTHER cities (city, its group and its neighbours out).
Calibration residuals of the other cities: 'seen' = agn_visto (their past was in training, what a naive system stores) or 'loo' = agn_fora (each made by a model that never saw that city).
Scales: B = lead x block mean |r|; C0 = trees without any own-error input (a station on its first day); C = trees with own recent error size. '+f' = times the shrunk 30-day own-station factor.
Out-of-fold scales by GROUP of cities (never the city itself), so tables and shrinkage see a realistic spread between stations. E = quantile trees (loo only)."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/i1')
from comum import *; import time,json
cal=sys.argv[1]; obs=np.load(f'{A.R}/explora/obs.npy')[...,0]; Fv,Ff=base('agn_visto'),base('agn_fora'); XF=[]
for nome,F in(('v',Fv),('f',Ff)):
    p=f'{DIR}/X_agn{nome}.npy'
    if not os.path.exists(p): x,N=atributos(carrega(F)); np.save(p,x.astype(np.float32))
    XF.append(np.load(p,mmap_mode='r'))
Xc=np.array(XF[0] if cal=='seen' else XF[1]); Xt=np.array(XF[1]); rc=obs[...,None]-(Fv if cal=='seen' else Ff); rt=obs[...,None]-Ff; nc,n,nl,nk=Xt.shape; h=np.arange(n); cel=celulas(); fino=ralo(n); B3=A.blocos((2025,5,1),(2026,2,1),3); SEM=[i for i in range(nk) if i<nk-4]; NT=FIM-T0
arms=['B','B+f','C0','C0+f','C','C+f']+(['E'] if os.environ.get('COM_E') else []); R={k:np.full((nc,NT,nl,len(PS)),np.nan,np.float32) for k in arms}; info=[]; t0=time.time()
def linhas(cs,i,j,r=None):
    m=np.zeros((nc,n,nl),bool); m[np.ix_(cs,np.arange(i,j))]=True; return m if r is None else m&np.isfinite(r)
def ajuste_grupos(cals,g,tr,a,b,cols,alvo,par,sd):
    """[out-of-group prediction for the calibration cities on training range], [prediction for the test cities from a-31 days on]"""
    P=np.full((nc,n,nl),np.nan,np.float32); f3=np.broadcast_to(fino[None,:,None],(nc,n,nl))
    for gg in A.GRUPOS:
        te=[c for c in gg if c in cals]
        if not te: continue
        tc=[c for c in cals if c not in VIZ(gg)]; m=ajusta(Xc[...,cols].reshape(-1,len(cols)),alvo.reshape(-1),(linhas(tc,H0,tr,alvo)&f3).reshape(-1),par,sd); q=linhas(te,H0,tr); P[q]=m.predict(Xc[...,cols][q],num_threads=NAC['num_threads'])
    m=ajusta(Xc[...,cols].reshape(-1,len(cols)),alvo.reshape(-1),(linhas(cals,H0,tr,alvo)&f3).reshape(-1),par,sd); q=linhas(g,max(H0,a-24*35),b); P[q]=m.predict(Xt[...,cols][q],num_threads=NAC['num_threads']); return P
def fator(z,cals,tr,m,kappa=None):
    az=np.abs(z); L=[janela(az[...,l]/m[l],24*(l+1),720,120) for l in range(nl)]; f=np.stack([x[0] for x in L],2); q=np.stack([x[1] for x in L],2)
    if kappa is None: t=linhas(cals,H0+720,tr)&np.isfinite(f)&np.isfinite(az); u=f[t]-1; bb=float((u*((az/m)[t]-1)).sum()/(u*u).sum()); bb=min(max(bb,.05),.98); kappa=720*(1-bb)/bb
    return np.where(np.isfinite(f),(np.nan_to_num(f)*q+kappa)/(q+kappa),1.).astype(np.float32),kappa
for g in A.GRUPOS:
    cals=[c for c in range(nc) if c not in VIZ(g)]; ix=np.array(g)
    for a,b in B3:
        tr=a-A.EMBARGO; tm=linhas(cals,H0,tr,rc); te=slice(a,b); s_=slice(a-T0,b-T0)
        # residual array that is 'rc' for calibration cities and 'rt' for the test cities
        r=rc.copy(); r[ix]=rt[ix]
        def fecha(nome,s,peso):
            z=r/s; Q=tabela(z,tm,cel); R[nome][ix,s_]=np.nan_to_num(R[nome][ix,s_])+peso*aplica(Q,cel[ix,te],s[ix,te]); m=np.array([np.nanmean(np.abs(z[...,l][tm[...,l]])) for l in range(nl)]); gf,ka=fator(z,cals,tr,m); Qg=tabela(z/gf,tm,cel); R[nome+'+f'][ix,s_]=np.nan_to_num(R[nome+'+f'][ix,s_])+peso*aplica(Qg,cel[ix,te],s[ix,te]*gf[ix,te]); return ka,[round(float(np.nanmean(gf[c,te])),2) for c in g]
        mb=np.stack([np.stack([np.abs(r[...,l])[tm[...,l]&(cel==q)].mean() for q in range(8)]) for l in range(nl)]); s=np.stack([mb[l][cel] for l in range(nl)],2).astype(np.float32); i0=fecha('B',s,1.)
        for sd in(1,2,3):
            with A.vaga(): s0=np.maximum(ajuste_grupos(cals,g,tr,a,b,SEM,np.abs(rc),{},sd),.15); s1=np.maximum(ajuste_grupos(cals,g,tr,a,b,list(range(nk)),np.abs(rc),{},sd),.15)
            i1=fecha('C0',s0,1/3); i2=fecha('C',s1,1/3); info.append(dict(grupo=g,bloco=a,seed=sd,B=i0,C0=i1,C=i2))
            if os.environ.get('COM_E'):
                with A.vaga(): q1,q5,q9=[ajuste_grupos(cals,g,tr,a,b,list(range(nk)),rc,dict(objective='quantile',alpha=al),sd) for al in(.1,.5,.9)]
                q1=np.minimum(q1,q5-.1); q9=np.maximum(q9,q5+.1); u=np.where(r>=q5,(r-q5)/(q9-q5),(r-q5)/(q5-q1)); U=np.quantile(u[tm],PS); d=float(np.quantile(np.maximum(q1-r,r-q9)[tm],.8)); qe=q5[ix,te][...,None]+U*np.where(U>=0,(q9-q5)[ix,te][...,None],(q5-q1)[ix,te][...,None]); qe[...,I10]=q1[ix,te]-d; qe[...,I90]=q9[ix,te]+d; R['E'][ix,s_]=np.nan_to_num(R['E'][ix,s_])+qe.astype(np.float32)/3
        print(cal,g,a,f'{time.time()-t0:.0f}s kappa',[round(x[0]) for x in(i0,i1,i2)],'fator medio',i0[1],i1[1],i2[1],flush=True)
for k,v in R.items(): np.save(f'{DIR}/q_nv_{cal}_{k}.npy',v)
json.dump(info,open(f'{DIR}/nao_vista_{cal}.json','w'),default=float); print('fim',cal,flush=True)
