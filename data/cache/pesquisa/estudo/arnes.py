"""Shared harness of the study. Every experiment imports this file; nothing here reads data after the tier it was asked for.

Shapes: D['T'][city,hour,lead,model]; D['obs'][city,hour,k] (names in OBS). hour 0 = 2024-02-01 00 UTC. lead index l = l+1 days.
ISSUE TIME of row (hour h, lead l) is h-24*(l+1). Allowed inputs: observations at hours <= issue; forecasts (hour h', lead l') with h'-24*(l'+1) <= issue.
So the same lead may only look BACK in valid time; looking ahead by up to 24 h needs lead l+1."""
import json,os,sys,time,hashlib,datetime as dt,numpy as np
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','dados'); AQUI=os.path.dirname(os.path.abspath(__file__))
OBS=['temp','dew','ws','wd','gust','pres','rain','thunder','amount','cloud']; EMBARGO=7*24
CID=['sao_paulo','rio_de_janeiro','sao_jose_dos_campos','campinas','new_york','los_angeles','london','berlin','oslo','tokyo','shanghai','chongqing','nanjing','dubai']
LAT=np.array([-23.627,-22.910,-23.229,-23.007,40.779,33.938,51.505,52.381,59.942,35.553,31.209,29.718,31.739,25.254]); LON=np.array([-46.655,-43.163,-45.861,-47.135,-73.9692,-118.387,0.055,13.531,10.720,139.781,121.337,106.639,118.863,55.366]); ELEV=np.array([802,6,640,659,33,30,10,48,94,5,2,416,27,5.])
M7=['ecmwf_ifs025','gfs_seamless','icon_seamless','gem_seamless','jma_seamless','meteofrance_seamless','ecmwf_aifs025_single']
hora=lambda *a:int((dt.datetime(*a)-dt.datetime(2024,2,1)).total_seconds()//3600)
def carrega(camada='explora',chaves=None):
    """explora: 2024-02-01..2026-01-31. confirma: idem + 2026-02-01..2026-09-21 (allowed once per surviving candidate, via confirma.py)."""
    p=f'{R}/{camada}'; D={f[:-4]:np.load(f'{p}/{f}') for f in sorted(os.listdir(p)) if f.endswith('.npy') and (chaves is None or f[:-4] in chaves)}; return D
def blocos(ini=(2025,2,1),fim=(2026,2,1),meses=2):
    """Walk-forward test blocks [(a,b)] in hours; train on everything before a-EMBARGO."""
    L=[]; y,m=ini[:2]
    while (y,m,1)<fim: a=hora(y,m,1); m+=meses; y,m=(y+(m-1)//12,(m-1)%12+1); L.append((a,min(hora(y,m,1),hora(*fim))))
    return L
def sol(n,lat,lon):
    """solar hour [city,hour] and season position 0..1 (shifted half a year in the south)"""
    h=np.arange(n); s=(h[None,:]%24+lon[:,None]/15)%24; d0=dt.date(2024,2,1); doy=np.array([(d0+dt.timedelta(days=int(k))).timetuple().tm_yday for k in range(n//24+1)])[h//24]
    return s.astype(np.float32),((doy[None,:]+np.where(lat[:,None]<0,182.6,0))/365.25).astype(np.float32)
def atras(x,k):
    """value k hours earlier along axis 1 (NaN before the start); k>=0 only: the future is not reachable from here"""
    assert k>=0; y=np.full_like(x,np.nan); 
    if k<x.shape[1]: y[:,k:]=x[:,:x.shape[1]-k] if k else x
    return y
def media_nan(L,minimo=1):
    s=np.zeros_like(L[0],np.float64); n=np.zeros(L[0].shape,np.int32)
    for x in L: ok=np.isfinite(x); s[ok]+=x[ok]; n+=ok
    return np.where(n>=minimo,s/np.maximum(n,1),np.nan).astype(np.float32)
def tabela_v3(D,lat=LAT,lon=LON,elev=ELEV,cidade=True):
    """The production (v3) features, vectorised. Returns X[city,hour,lead,k], names, baseline mean[city,hour,lead]"""
    T=D['T']; nc,n,nl,nm=T.shape; o=D['obs'][...,0]
    with np.errstate(all='ignore'):
        import warnings; warnings.simplefilter('ignore'); mu=np.nanmean(T,-1); sd=np.nanstd(T,-1,ddof=1); am=np.nanmax(T,-1)-np.nanmin(T,-1)
    cnt=np.isfinite(T).sum(-1).astype(np.float32); e0=o-mu[:,:,0]; em=o[...,None]-T[:,:,0]; so,es=sol(n,lat,lon); w=2*np.pi; F=[]; N=[]
    cu=np.nancumsum(np.pad(e0,((0,0),(1,0))),1); cn=np.cumsum(np.pad(np.isfinite(e0),((0,0),(1,0))),1)
    def b24(k):  # mean error of the 24 h ending k hours back, at least 8 values
        i=np.arange(n)-k; a=np.clip(i-23,0,n); b=np.clip(i+1,0,n); q=cn[:,b]-cn[:,a]; return np.where(q>=8,(cu[:,b]-cu[:,a])/np.maximum(q,1),np.nan)
    for l in range(nl):
        k=24*(l+1); ph=lambda v:D[v][:,:,l,0]; f=[]
        ad=lambda nome,x:(f.append(np.broadcast_to(np.asarray(x,np.float32),(nc,n))),N.append(nome) if l==0 else None)
        ad('lead',l+1.); ad('mean',mu[:,:,l]); ad('std',sd[:,:,l]); ad('range',am[:,:,l]); ad('models',cnt[:,:,l])
        for m in range(nm): ad('d_'+M7[m],T[:,:,l,m]-mu[:,:,l])
        ad('bias_24h',b24(k)); B=[atras(e0,k+24*d) for d in range(28)]
        for d in(1,3,7,28): ad(f'bias_{d}d',media_nan(B[:d]))
        for a,x in(('hour_sin',np.sin(so*w/24)),('hour_cos',np.cos(so*w/24)),('hour_sin2',np.sin(so*w/12)),('hour_cos2',np.cos(so*w/12)),('season_sin',np.sin(es*w)),('season_cos',np.cos(es*w)),('solar_hour',so)): ad(a,x)
        ad('dt24',mu[:,:,l]-atras(mu[:,:,l],24)); ad('dt3',mu[:,:,l]-atras(mu[:,:,l],3))
        if cidade: ad('lat',lat[:,None]); ad('lon',lon[:,None]); ad('elevation',elev[:,None]); ad('city',np.arange(nc)[:,None])
        r=np.radians(ph('I_wd')); ad('dew_gap',T[:,:,l,2]-ph('I_dew')); ad('cloud',ph('I_cloud')); ad('wind',ph('I_ws')); ad('wind_u',-ph('I_ws')*np.sin(r)); ad('wind_v',-ph('I_ws')*np.cos(r)); ad('gust',ph('I_gust')); ad('pressure',ph('I_pres')); ad('radiation',ph('I_rad'))
        ad('dp24',ph('I_pres')-atras(ph('I_pres'),24)); ad('radiation_6h',media_nan([atras(ph('I_rad'),j) for j in range(6)])); ad('cape',ph('G_cape')); ad('gfs_cloud',ph('G_cloud'))
        for m in range(nm): ad('bias28_'+M7[m],media_nan([atras(em[:,:,m],k+24*d) for d in range(28)]))
        F.append(np.stack(f,-1))
    return np.stack(F,2),N,mu
GBDT=dict(objective='regression',learning_rate=.05,num_leaves=63,min_data_in_leaf=300,lambda_l2=5.,bagging_fraction=.7,bagging_freq=1,feature_fraction=.7,verbosity=-1,num_threads=int(os.environ.get('FIOS','8')),seed=7,deterministic=True,force_row_wise=True)
def treina(X,y,ok,par=None,arvores=500,peso=None):
    import lightgbm as lgb
    p={**GBDT,**(par or {})}
    with vaga(): return lgb.train(p,lgb.Dataset(X[ok],y[ok],weight=None if peso is None else peso[ok],free_raw_data=True),arvores)
def caminhada(X,alvo,B=None,par=None,arvores=500,cidades=None,passo=1,treino=None,peso=None):
    """Walk-forward forecast of alvo[city,hour,lead] from X[city,hour,lead,k]. cidades = cities allowed in training (None = all); passo = keep 1 of `passo` hours in training.
    treino: optional boolean mask [city,hour,lead]. Returns P[city,hour,lead] (NaN outside the test blocks)."""
    nc,n,nl,k=X.shape; P=np.full((nc,n,nl),np.nan,np.float32); Z=X.reshape(-1,k); y=alvo.reshape(-1); h=np.broadcast_to(np.arange(n)[None,:,None],(nc,n,nl)).reshape(-1); c=np.broadcast_to(np.arange(nc)[:,None,None],(nc,n,nl)).reshape(-1)
    base=np.isfinite(y)&(h>=28*24)&(h%passo==0); base&=np.isin(c,cidades) if cidades is not None else True; base&=treino.reshape(-1) if treino is not None else True
    for a,b in(B or blocos()):
        m=treina(Z,y,base&(h<a-EMBARGO),par,arvores,None if peso is None else peso.reshape(-1)); s=(h>=a)&(h<b); P.reshape(-1)[s]=m.predict(Z[s],num_threads=GBDT['num_threads'])
    return P
GRUPOS=[[0,4,9],[1,5,8],[2,3,6,13],[7,10],[11,12]]
def deixa_fora(X,alvo,B=None,grupos=GRUPOS,**k):
    """Forward in time AND out in space: every city is predicted by models that never saw it, nor its neighbours (SP/SJC/Campinas together, the three Chinese cities together)."""
    P=np.full(alvo.shape,np.nan,np.float32)
    for g in grupos:
        f=set(g)|({0,2,3} if set(g)&{0,2,3} else set())|({10,11,12} if set(g)&{10,12} else set()); P[g]=caminhada(X,alvo,B,cidades=[c for c in range(alvo.shape[0]) if c not in f],**k)[g]
    return P
# ---- CPU/GPU slots: at most VAGAS (1) trainings at a time over all processes, 1 on the GPU
import contextlib,fcntl
@contextlib.contextmanager
def vaga(tipo='cpu'):
    os.makedirs(f'{AQUI}/.vagas',exist_ok=True); n=1 if tipo=='gpu' else int(os.environ.get('VAGAS','1')); fs=[open(f'{AQUI}/.vagas/{tipo}{i}','w') for i in range(n)]; pego=None
    while pego is None:
        for f in fs:
            try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB); pego=f; break
            except BlockingIOError: pass
        else: time.sleep(.2)
    try: yield
    finally: fcntl.flock(pego,fcntl.LOCK_UN); [f.close() for f in fs]
# ---- comparison
def ganho(la,lb,cid=None,sem=7,reps=2000,semente=1,blocos_t=6):
    """Paired comparison of two loss arrays [city,hour,...] (same shape, NaN = not scored). Positive = b better than a.
    Mean of the cities' relative gains (%), 95 % interval and two-sided p from a bootstrap over whole weeks (all cities together), share of cities and time blocks that improve."""
    ok=np.isfinite(la)&np.isfinite(lb); A=np.where(ok,la,0.); Bb=np.where(ok,lb,0.); ax=tuple(range(2,la.ndim)); A,Bb,Q=(x.sum(ax) if ax else x for x in(A,Bb,ok.astype(float))); nc,n=A.shape; w=24*sem; nw=n//w
    f=lambda x:x[:,:nw*w].reshape(nc,nw,w).sum(2); A,Bb,Q=f(A),f(Bb),f(Q); u=Q.sum(0)>0; A,Bb,Q=A[:,u],Bb[:,u],Q[:,u]; cs=[i for i in range(nc) if Q[i].sum()>0 and (cid is None or i in cid)]; A,Bb,Q=A[cs],Bb[cs],Q[cs]
    g=lambda ix:100*(1-Bb[:,ix].sum(1)/A[:,ix].sum(1)).mean(); nw=A.shape[1]; al=np.arange(nw); pt=g(al); rng=np.random.default_rng(semente); S=np.array([g(rng.integers(0,nw,nw)) for _ in range(reps)]); lo,hi=np.nanpercentile(S,[2.5,97.5]); p=min(1.,2*min((S<=0).mean(),(S>=0).mean())+1/reps)
    pc=100*(1-Bb.sum(1)/A.sum(1)); bt=[g(x) for x in np.array_split(al,min(blocos_t,nw))]
    return dict(ganho=round(float(pt),3),ic95=[round(float(lo),3),round(float(hi),3)],p=round(float(p),4),cidades_melhoram=round(float((pc>0).mean()),2),blocos_melhoram=round(float(np.mean([x>0 for x in bt])),2),perda_a=round(float((A.sum(1)/Q.sum(1)).mean()),4),perda_b=round(float((Bb.sum(1)/Q.sum(1)).mean()),4),semanas=int(nw),por_cidade={CID[i] if nc==14 else i:round(float(x),2) for i,x in zip(cs,pc)} if len(cs)<=20 else None)
QS=np.round(np.arange(.05,.951,.05),2)
def pinball(y,q,qs=QS):
    """q[...,len(qs)]; 2*mean pinball = CRPS approximation"""
    d=y[...,None]-q; return 2*np.mean(np.maximum(qs*d,(qs-1)*d),-1)
def intervalo(y,lo,hi,a=.2): return (hi-lo)+2/a*np.maximum(lo-y,0)+2/a*np.maximum(y-hi,0)
def crps_normal(y,m,s):
    from scipy.special import erf
    z=(y-m)/s; return s*(z*erf(z/np.sqrt(2))+2*np.exp(-z*z/2)/np.sqrt(2*np.pi)-1/np.sqrt(np.pi))
# ---- guards
def permuta_dias(x,semente=0):
    """Negative control: x[city,hour,...] with whole days shuffled inside city and calendar month (keeps diurnal and seasonal cycles, destroys the weather)"""
    rng=np.random.default_rng(semente); nc,n=x.shape[:2]; nd=n//24; y=x[:,:nd*24].reshape(nc,nd,24,*x.shape[2:]); d0=dt.date(2024,2,1); mes=np.array([(d0+dt.timedelta(days=i)).strftime('%Y%m') for i in range(nd)]); z=y.copy()
    for c in range(nc):
        for m in np.unique(mes): i=np.flatnonzero(mes==m); z[c,i]=y[c,rng.permutation(i)]
    out=x.copy(); out[:,:nd*24]=z.reshape(nc,nd*24,*x.shape[2:]); return out
def testa_causal(f,D,t0=None,semente=0):
    """f(D)->X[city,hour,lead,...]. Destroys everything unknown at issue time t0; rows issued at or before t0 must not change. Raises if they do."""
    n=D['obs'].shape[1]; t0=t0 or n//2; rng=np.random.default_rng(semente); E={}
    for k,x in D.items():
        x=x.copy()
        if k=='obs' or k.startswith('OBS'): x[:,t0+1:]=rng.normal(50,30,x[:,t0+1:].shape)
        elif x.ndim>=4:
            off=4 if k in('TL','PL','WL') else 1
            for l in range(x.shape[2]): i=t0+24*(l+off)+1; x[:,i:,l]=rng.normal(50,30,x[:,i:,l].shape)
        elif k.startswith('Z'): x[:,max(0,t0-5):]=rng.normal(50,30,x[:,max(0,t0-5):].shape)  # stitched day-0 series: known ~6 h after valid time
        E[k]=x
    a,b=f(D),f(E); a,b=(a[0],b[0]) if isinstance(a,tuple) else (a,b); ruim=0
    for l in range(a.shape[2]): i=t0+24*(l+1)+1; p,q=a[:,:i,l],b[:,:i,l]; ruim+=int((~((p==q)|(np.isnan(p)&np.isnan(q)))).sum())
    assert ruim==0,f'LEAK: {ruim} feature values changed when the future was destroyed'; return True
def registra(nome,**k):
    """append one line to the ledger; every trial, good or bad"""
    with open(f'{AQUI}/ledger.jsonl','a') as f: f.write(json.dumps(dict(quando=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),nome=nome,**k),ensure_ascii=False,default=float)+'\n')
# ---- Amendment 7: Student t on weekly values (14 cities) and two-way clusters, 8-degree cells x weeks (pool)
def _sem(x,w=168):
    nw=x.shape[1]//w; return np.nansum(x[:,:nw*w].reshape(x.shape[0],nw,w),2)
def ganho_t(la,lb,cid=None,w=168):
    """la,lb [city,hour,...]: mean of the cities' relative gains in %, interval and one-sided p from a t on weekly values (all cities together). Use w=336 for seen-vs-unseen contrasts."""
    from scipy import stats
    ok=np.isfinite(la)&np.isfinite(lb); ax=tuple(range(2,la.ndim)); f=lambda x:_sem(np.where(ok,x,0.).sum(ax) if ax else np.where(ok,x,0.),w); a,b=f(la),f(lb)
    if cid is not None: a,b=a[cid],b[cid]
    u=a.sum(0)>0; a,b=a[:,u],b[:,u]; k=a.shape[1]; R=b.sum(1)/a.sum(1); z=(-100*(b-R[:,None]*a)/a.mean(1,keepdims=True)).mean(0); g=100*(1-R).mean(); se=z.std(ddof=1)/np.sqrt(k); q=stats.t.ppf(.975,k-1); return dict(ganho=round(float(g),3),ic=[round(float(g-q*se),3),round(float(g+q*se),3)],p=float(1-stats.t.cdf(g/se,k-1)),blocos=k,por=np.round(100*(1-R),2).tolist())
def ganho_pool(a,b,cel,w=None):
    """a,b [station,week] summed losses on the same rows. Mean of the stations' relative gains in %, with two-way clustered error (Cameron-Gelbach-Miller) over 8-degree cells and weeks: valid for 'any place, any week'."""
    from scipy import stats
    u=a.sum(0)>0; a,b=a[:,u],b[:,u]; k=a.sum(1)>0; a,b,cel=a[k],b[k],np.asarray(cel)[k]; N,W=a.shape; R=b.sum(1)/a.sum(1); gi=100*(1-R); g=gi.mean(); u_=-100*(b-R[:,None]*a)/a.sum(1,keepdims=True); psi=((gi-g)[:,None]/W+u_)/N; cs,ci=np.unique(cel,return_inverse=True); C=len(cs); pc=np.zeros((C,W)); np.add.at(pc,ci,psi); vc=(pc.sum(1)**2).sum()*C/(C-1); vw=(pc.sum(0)**2).sum()*W/(W-1); vi=(pc**2).sum(); se=np.sqrt(max(vc+vw-vi,vc,vw)); q=stats.t.ppf(.975,min(C,W)-1)
    return dict(ganho=round(float(g),3),ic=[round(float(g-q*se),3),round(float(g+q*se),3)],ep=round(float(se),4),p=float(1-stats.t.cdf(g/se,min(C,W)-1)),estacoes=N,celulas=C,semanas=W,melhoram=round(float((gi>0).mean()),3),mediana=round(float(np.median(gi)),3))
