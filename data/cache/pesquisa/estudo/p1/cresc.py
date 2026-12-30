"""H-P1. Growth of run-to-run differences and of forecast errors.
Fixed before running (after seeing only the table of tab.py): saturation = mean square of the same quantity between forecasts 10..20 days apart (same hour, same bias filter);
growth by the law dE/dt=(S+alpha E)(1-E/Einf); estimators: (L) Lorenz exponent between two ages, alpha_L=logit(y2)-logit(y1), y=D/Dinf (g=0); (F) regression of dy/(1-ym)/ym on 1/ym over ages 1..6 (g free), models pooled.
Age 0 (0-6 h) is kept in the registered test A1 and reported apart, because D(0)>D(1) in most models = the first hours do not lie on the growth curve.
Tests: A1 registered (fit ages 0..3 of year 1, predict ages 4..7 of year 2); A2 the same with ages 1..3 (decided after the table, exploratory); B shape learned in year 1 on ages 1..7, level from ages 1..3 of year 2."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1')
from comum import *
F,o=tudo(); R={}
# --- fixed-composition means: X4 (ages 0..7) and X6 = global physical models of that city (ages 0..3)
X4=F[...,[0,1,3,4]].mean(-1); w6=np.where(NINHO|(np.arange(7)==6),0,1.)[:,None,None,:]; X6=np.where(np.isfinite(F[...,:6]).all(-1)|True,(np.nan_to_num(F)*w6).sum(-1)/w6.sum(-1),np.nan); X6[~np.isfinite(np.where(w6>0,F,0)).all(-1)]=np.nan
G=np.concatenate([F,X4[...,None],X6[...,None]],-1); NOME=CURTO+['MEAN4','MEAN6']; nm=9; nest=np.concatenate([NINHO,np.zeros((14,2),bool)],1)
d=limpa(G[:,:,:-1]-G[:,:,1:]); e=limpa(G-o[:,:,None,None]); v=limpa(G[:,:,1:]-G[:,:,:1])
sat=np.stack([limpa(G[:,:,1]-A.atras(G[:,:,1],24*s)) for s in range(10,21,2)],-1); sato=np.stack([limpa(A.atras(G[:,:,1],24*s)-o[:,:,None]) for s in range(10,21,2)],-1)
def sem(x,ok): return semanas(x.astype(np.float64)**2,ok)
def cheio(x,ks):  # complete case over ages
    ok=np.isfinite(x); full=ok[:,:,ks].all(2,keepdims=True); return ok&full
hd=np.repeat(np.arange(ND),24); W=pesos(104); nb=len(W); ano1=np.arange(104)<52
def bs(x,ok,mask=None,w=W):
    ok=ok if mask is None else ok&mask.reshape(mask.shape+(1,)*(x.ndim-2)); s,n=sem(x,ok); s=np.moveaxis(s,1,0).reshape(104,-1); n=np.moveaxis(n,1,0).reshape(104,-1); q=w@n; return np.where(q>24*7*4,(w@s)/np.maximum(q,1),np.nan).reshape(len(w),x.shape[0],*x.shape[2:])
ver=np.stack([np.repeat(verao(c),24) for c in range(14)]); T={}
okd3,okd7=cheio(d,[0,1,2]),cheio(d,[0,1,2,3,4,5]); oke3,oke7=cheio(e,[0,1,2,3]),cheio(e,[0,1,2,3,4,5,6])
for est,mk in(('year',None),('summer',ver),('winter',~ver)):
    T[est]=dict(D3=bs(d[:,:,:3],okd3[:,:,:3],mk),D7=bs(d[:3],okd7[:3],None if mk is None else mk[:3]),M3=bs(e[:,:,:4],oke3[:,:,:4],mk),M7=bs(e[:3],oke7[:3],None if mk is None else mk[:3]),V3=bs(v[:,:,:3],cheio(v,[0,1,2])[:,:,:3],mk),
        Di=bs(sat,np.isfinite(sat),mk).mean(-1),Mi=bs(sato,np.isfinite(sato),mk).mean(-1))
logit=lambda y:np.log(y/(1-y)); fis=[0,1,2,3,4,5]
def grupo(x,cs,ms): # mean over (city,model) pairs that are the same model at all ages
    p=[(c,m) for c in cs for m in ms if not nest[c,m]]; return np.nanmean(np.stack([x[:,c,...,m] for c,m in p]),0)
R['growth_pairs']={}
print('LORENZ exponent alpha_L per day (mean-square), ages 1->2 days old, and amplitude doubling time 2ln2/alpha [days]; D in C2')
for est in T:
    t=T[est]
    for gn,cs in(('BR',BR),('OUT',OUT)):
        for nome,ms in [('6 physical',fis),('AIFS',[6]),('MEAN6',[8])]+[(CURTO[m],[m]) for m in fis]:
            y=grupo(t['D3']/t['Di'][:,:,None,:],cs,ms); D=grupo(t['D3'],cs,ms); al=logit(y[:,2])-logit(y[:,1]); a01=logit(y[:,1])-logit(y[:,0]); me=grupo(t['M3'],cs,ms); mi=grupo(t['Mi'],cs,ms); vv=grupo(t['V3'],cs,ms)
            r=dict(D=[round(float(x),3) for x in D[0]],Dinf=pt(grupo(t['Di'],cs,ms),2),alpha01=pt(a01),alpha12=pt(al),doubling_days=dict(v=round(float(2*np.log(2)/al[0]),2),ic=[round(float(2*np.log(2)/max(x,1e-6)),2) for x in np.nanpercentile(al[1:],[97.5,2.5])]),MSE_obs=[round(float(x),3) for x in me[0]],Minf=round(float(mi[0]),2),MSE_vs_F0=[round(float(x),3) for x in vv[0]],dM12_over_M1=pt(me[:,2]/me[:,1]-1),dM23_over_M2=pt(me[:,3]/me[:,2]-1),rho12=pt(D[:,1]/(me[:,2]-me[:,1]),2),rho23=pt(D[:,2]/(me[:,3]-me[:,2]),2))
            R['growth_pairs'][f'{est}|{gn}|{nome}']=r
            if est!='year' and nome not in('6 physical','AIFS','MEAN6'): continue
            print(f"{est:7}{gn:4}{nome:11} D {r['D']} Dinf {r['Dinf']['v']:6.2f} | a(0-1) {r['alpha01']['v']:+.2f} {r['alpha01']['ic']} a(1-2) {r['alpha12']['v']:+.3f} {r['alpha12']['ic']} dbl {r['doubling_days']['v']} {r['doubling_days']['ic']} | MSEobs {r['MSE_obs']} inf {r['Minf']} | vsF0 {r['MSE_vs_F0']} | rho12 {r['rho12']['v']} {r['rho12']['ic']} rho23 {r['rho23']['v']} {r['rho23']['ic']}")
# --- ages 1..7, Sao Paulo + Rio (two full years) : local exponents and the free law
print('\nSP+RJ, ages up to 7 d: local exponent alpha_L(k->k+1), free law fit (S/Dinf, alpha), implied floor')
R['growth_long']={}
def reta(y,ks): # weighted regression of dy/(1-ym) on ym, weights 1/ym^2 ; y [B,p,k]
    ym=(y[...,1:]+y[...,:-1])/2; dy=np.diff(y,axis=-1)/(1-ym); yy=(dy/ym)[...,ks].reshape(len(y),-1); xx=(1/ym)[...,ks].reshape(len(y),-1); xm,mm=xx.mean(1),yy.mean(1); S=((xx-xm[:,None])*(yy-mm[:,None])).sum(1)/((xx-xm[:,None])**2).sum(1); return mm-S*xm,S
for est in T:
    t=T[est]
    for nome,ms in [('4 physical',[0,1,3,4]),('AIFS',[6]),('MEAN4',[7]),('ICON',[2])]+[(CURTO[m],[m]) for m in(0,1,3,4)]:
        K=6 if nome=='ICON' else 7; Y=np.stack([t['D7'][:,c,:K,m]/t['Di'][:,c,None,m] for c in(0,1) for m in ms],1); y=Y.mean(1); aL=np.diff(logit(y),axis=1); al,S=reta(Y,list(range(1,K-1))); fl=-S/al
        D=np.mean([t['D7'][:,c,:K,m] for c in(0,1) for m in ms],0); me=np.mean([t['M7'][:,c,:K+(nome!='ICON'),m] for c in(0,1) for m in ms],0)
        r=dict(D=[round(float(x),3) for x in D[0]],y=[round(float(x),4) for x in y[0]],alpha_local=[pt(aL[:,k]) for k in range(aL.shape[1])],alpha=pt(al),S_over_Dinf=pt(S,4),floor_over_Dinf=pt(fl,4),floor_C2=round(float(fl[0]*np.mean([t['Di'][0,c,m] for c in(0,1) for m in ms])),3),doubling_days=round(float(2*np.log(2)/al[0]),2),doubling_ic=[round(float(2*np.log(2)/max(x,1e-6)),2) for x in np.nanpercentile(al[1:],[97.5,2.5])],MSE_obs=[round(float(x),3) for x in me[0]],Dinf=round(float(np.mean([t['Di'][0,c,m] for c in(0,1) for m in ms])),2))
        R['growth_long'][f'{est}|{nome}']=r
        print(f"{est:7}{nome:11} D {r['D']} Dinf {r['Dinf']} | alpha_L "+' '.join(f"{x['v']:+.2f}" for x in r['alpha_local'])+f" | law alpha {r['alpha']['v']:.2f} {r['alpha']['ic']} S/Dinf {r['S_over_Dinf']['v']} {r['S_over_Dinf']['ic']} floor {r['floor_C2']} C2 dbl {r['doubling_days']} {r['doubling_ic']} | MSEobs {r['MSE_obs']}")
json.dump(R,open(P1+'/cresc.json','w'),indent=1)
# --- out-of-sample tests
W1,W2=pesos(52,1000,11),pesos(52,1000,12); nb=1001; z=np.zeros((nb,52)); w1,w2=np.concatenate([W1,z],1),np.concatenate([z,W2],1); ms=[0,1,2,3,4,7]; cs=[0,1,2]
sel=lambda x:np.moveaxis(x[:,cs][...,ms],-1,2).reshape(nb,len(cs)*len(ms),-1)
okE=np.isfinite(e[:3]); full=okE[:,:,:7].all(2,keepdims=True); 
M1=sel(np.where(True,bs(e[:3],okE&okE[:,:,:4].all(2,keepdims=True),None,w1),0)); M1f=sel(bs(e[:3],okE&full,None,w1)); M2=sel(bs(e[:3],okE&full,None,w2)); Mi1=bs(sato[:3],np.isfinite(sato[:3]),None,w1).mean(-1)[:,:,ms].reshape(nb,-1); Di1=bs(sat[:3],np.isfinite(sat[:3]),None,w1).mean(-1)[:,:,ms].reshape(nb,-1); D1=sel(bs(d[:3],np.isfinite(d[:3])&np.isfinite(d[:3,:,:3]).all(2,keepdims=True),None,w1))
def ajusta(M,ls,al,Mi,modo,g=None):
    """least squares in ln M over ages ls. line: (level,slope); law: (level,S) with alpha given; g given -> only the level is free. Returns function of age."""
    l0=ls[0]; t=np.array(ls)-l0; y=np.log(M[...,ls]); th=np.stack([y[...,0],(M[...,ls[-1]]-M[...,ls[0]])/(ls[-1]-ls[0])],-1) if g is None else y[...,:1].copy()
    def f(th,t):
        E0=np.minimum(np.exp(th[...,0]),.98*Mi); 
        if modo=='line': return np.maximum(E0[...,None]*(1+g[...,None]*t) if g is not None else E0[...,None]+th[...,1:2]*t,1e-3)
        S=th[...,1] if g is None else g*Mi; return np.maximum(lei(t,E0[...,None],al[...,None],S[...,None],Mi[...,None]),1e-3)
    for _ in range(40):
        r=y-np.log(f(th,t)); J=np.stack([(np.log(f(th+dl*np.eye(th.shape[-1])[i],t))-np.log(f(th,t)))/dl for i,dl in((i,1e-4) for i in range(th.shape[-1]))],-1); H=np.einsum('...ti,...tj->...ij',J,J)+1e-9*np.eye(th.shape[-1]); st=np.linalg.solve(H,np.einsum('...ti,...t->...i',J,r)[...,None])[...,0]; th=th+np.clip(st,-.5,.5)
    return lambda l:f(th,np.array(l,float)-l0)
al0=np.zeros_like(Mi1); alvo=[4,5,6,7]
def nota(P,nome):
    q=np.log(P/M2[...,alvo]); er=np.nanmean(np.abs(q),(1,2)); vi=np.nanmean(q,(1,2)); return dict(abs_log_error=pt(er,4),signed=pt(vi,4),by_age=[round(float(x),3) for x in np.nanmean(np.abs(q[0]),0)],signed_by_age=[round(float(x),3) for x in np.nanmean(q[0],0)],_er=er)
y1=(D1/Di1[...,None])[:,:,:3]; aA1,sA1=reta(y1,[0,1]); aA1c=np.clip(aA1,0,None); aA2=np.clip(np.mean(logit(y1[...,2])-logit(y1[...,1]),1),0,None); ex=lambda a:np.repeat(a[:,None],Mi1.shape[1],1)
print('\nalpha from year-1 ages 0..3: with age 0 (registered)',pt(aA1),'S/Dinf',pt(sA1),'| Lorenz from ages 1..3',pt(aA2)); res={}
for t,ls,al in(('A1',[0,1,2,3],aA1c),('A2',[1,2,3],aA2)):
    P={'law':ajusta(M1,ls,ex(al),Mi1,'law')(alvo),'satexp':ajusta(M1,ls,al0,Mi1,'law')(alvo),'line':ajusta(M1,ls,al0,Mi1,'line')(alvo),'persist':np.repeat(M1[...,3:4],4,-1)}
    # level-free version: rescale by year-2/year-1 ratio at ages of the fit
    k=np.exp(np.mean(np.log(M2[...,ls]/M1[...,ls]),-1))[...,None]; res[t]={n:nota(p,n) for n,p in P.items()}; res[t+'_relevel']={n:nota(p*k,n) for n,p in P.items()}
# B: shape from year 1 ages 1..7 (SP,RJ; per model pooled over the two cities), level from ages 1..3 of year 2
def forma(M,Mi,modo,ls):  # grid fit of one (alpha,g) per bootstrap row pooled over targets, relative to own level
    ix=[i for i in range(M.shape[1]) if np.isfinite(M[0,i,[1,4]]).all()]; best=np.full(len(M),np.inf); ba=np.zeros(len(M)); bg=np.zeros(len(M)); ga=[0.] if modo!='law' else np.arange(0,1.21,.05); gg=np.arange(-.2,.61,.01) if modo=='line' else np.arange(-.10,.201,.005)
    for a in ga:
        for g in gg:
            t=np.array(ls)-1.; E0=M[:,ix,1:2]; Q=np.maximum(E0*(1+g*t) if modo=='line' else lei(t,np.minimum(E0,.98*Mi[:,ix,None]),a,g*Mi[:,ix,None],Mi[:,ix,None]),1e-3) if (modo=='line' or abs(a+g)>1e-9) else np.repeat(E0,len(ls),-1); r=np.log(Q/M[:,ix][...,ls]); r=r-np.nanmean(r,-1,keepdims=True); s=np.nansum(r*r,(1,2)); u=s<best; best[u]=s[u]; ba[u]=a; bg[u]=g
    return ba,bg
P={}; par={}
for n in('law','satexp','line'):
    a,g=forma(M1f,Mi1,n,[1,2,3,4,5,6,7]); par[n]=dict(alpha=pt(a),g=pt(g)); P[n]=ajusta(M2,[1,2,3],ex(a),Mi1,'line' if n=='line' else 'law',ex(g))(alvo)
P['persist']=np.repeat(M2[...,3:4],4,-1); res['B']={n:nota(p,n) for n,p in P.items()}; print('B shapes',par); res['B_shapes']=par
for t in('A1','A1_relevel','A2','A2_relevel','B'):
    for n in('law','satexp','line','persist'): r=res[t][n]; print(f"{t:11}{n:8} |ln err| {r['abs_log_error']} signed {r['signed']} by age {r['by_age']} signed {r['signed_by_age']}")
    for n in('satexp','line'): x=res[t][n]['_er']-res[t]['law']['_er']; res[t]['law_minus_'+n]=dict(gain=pt(x,4),share=round(float((x[1:]>0).mean()),3)); print(f'     law better than {n} by',res[t]['law_minus_'+n])
    for n in('law','satexp','line','persist'): res[t][n].pop('_er')
    A.registra('p1_cresc_'+t,tipo='H-P1',**{n:res[t][n]['abs_log_error'] for n in('law','satexp','line','persist')},lei_menos_reta=res[t]['law_minus_line'])
R['oos']=res; R['M_year1']=np.round(M1[0],3).tolist(); R['M_year2']=np.round(M2[0],3).tolist(); json.dump(R,open(P1+'/cresc.json','w'),indent=1)
