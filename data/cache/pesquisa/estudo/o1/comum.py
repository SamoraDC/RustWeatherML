"""H-O1 shared code. Rows are (city c, issue hour t, hours ahead h=1..24); valid hour v=t+h. Base forecast F = v3_visto lead index 0 (known at v-24 <= t).
delta = delay of the newest observation (0 = value of hour t known at t, 1 = only t-1). j = newest hour <= t-delta with a valid error (at most 24 h old, as production does), k = v-j."""
import sys,os; sys.path[:0]=['/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo','/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/o1']
import arnes as A,numpy as np,json,datetime as dt,warnings; warnings.simplefilter('ignore')
AQ=os.path.dirname(os.path.abspath(__file__)); EST=os.path.dirname(AQ); PD=os.path.join(EST,'..','dados','explora'); H=24; N0=A.hora(2024,8,1); T0=A.hora(2025,2,1); BL=A.blocos(); BR=[0,1,2,3]
CAMPOS=['obs','T','P','I_dew','I_cloud','I_ws','I_wd','I_pres','I_rad','G_cloud','G_cape']
def dados(viz=False,base='v3_visto'):
    D=A.carrega(chaves=CAMPOS+(['OBS_vizinhos','OBS_todos'] if viz else [])); D['BASE']=np.load(f'{EST}/base/{base}.npy')[...,None]; return D
def ultimo(ok,delta,maxid=24):
    nc,n=ok.shape; m=np.maximum.accumulate(np.where(ok,np.arange(n)[None],-10**6),1); j=np.full((nc,n),-10**6); 
    if delta>0: j[:,delta:]=m[:,:n-delta]
    elif delta==0: j[:]=m
    else: j[:,:delta]=m[:,-delta:]   # only for the positive control of the leak test
    j[np.arange(n)[None]-j>maxid]=-10**6; return j
def pega(x,j): n=x.shape[1]; return np.where((j>=0)&(j<n),np.take_along_axis(x,np.clip(j,0,n-1),1),np.nan).astype(np.float32)
def movel(x,w,mi=None): return A.media_nan([A.atras(x,i) for i in range(w)],mi or max(1,w//3))
def mm(x,D=14,mi=4): return A.media_nan([A.atras(x,24*d) for d in range(1,D+1)],mi)   # same-hour mean of the 14 previous days
def uv(ws,wd): r=np.radians(wd); z=ws==0; return np.where(z,0,-ws*np.sin(r)).astype(np.float32),np.where(z,0,-ws*np.cos(r)).astype(np.float32)   # v>0: wind from the south
def acum(x): return np.cumsum(np.nan_to_num(x.astype(np.float64)),1)
def nascer(n,lat):
    d0=dt.date(2024,2,1); doy=np.array([(d0+dt.timedelta(days=int(k))).timetuple().tm_yday for k in range(n//24+2)])[np.arange(n)//24]; dec=.409*np.sin(2*np.pi*(doy-80)/365.25); return 12-12/np.pi*np.arccos(np.clip(-np.tan(np.radians(lat))[:,None]*np.tan(dec)[None],-1,1))
# ---------- own station
def prepara(D,delta,lat=A.LAT,lon=A.LON):
    o=D['obs']; nc,n=o.shape[:2]; F=D['BASE'][:,:,0,0].astype(np.float32); e=(o[...,0]-F).astype(np.float32); so,_=A.sol(n,lat,lon); j=ultimo(np.isfinite(e),delta); f0=lambda k:D[k][:,:,0,0]; t=np.arange(n)[None]
    E={'idade':np.where(j>=0,t-j,np.nan)}; E.update({f'e{l}':pega(e,j-l) for l in(0,1,2,3,6,12,24)}); E['tend3']=E['e0']-E['e3']; E.update({f'em{w}':pega(movel(e,w),j) for w in(3,6,24)}); E['so_j']=pega(so,j)
    fw=f0('I_ws')/3.6; fu,fv=uv(fw,f0('I_wd')); ou,ov=uv(o[...,2],o[...,3]); fc=np.nanmean(np.stack([f0('I_cloud'),f0('G_cloud')]),0)/100; pm=np.nanmean(D['P'][:,:,0],-1); an=lambda x:x-mm(x); X={}
    dd=an(o[...,1]-f0('I_dew')); X['dew0']=pega(dd,j); X['dew3']=pega(movel(dd,3),j); X['gap_o']=pega(o[...,0]-o[...,1],j); dp=o[...,5]-f0('I_pres'); X['pres0']=pega(an(dp),j); X['pres3']=pega(an(dp-A.atras(dp,3)),j)
    X['vento0']=pega(an(o[...,2]-fw),j); X['u0']=pega(an(ou-fu),j); X['v0']=pega(an(ov-fv),j); dc=o[...,9]-fc; X['nuv0']=pega(dc,j); X['nuv3']=pega(movel(dc,3),j); X['chuva_o3']=pega(movel(o[...,6],3),j); X['chuva_f3']=pega(movel(pm,3),j)
    na=nascer(n,lat); G=dict(F=F,std=np.nanstd(D['T'][:,:,0],-1),ws_f=fw,u_f=fu,v_f=fv,nuv_f=fc,rad_f=f0('I_rad'),gap_f=D['T'][:,:,0,2]-f0('I_dew'),ptend_f=f0('I_pres')-A.atras(f0('I_pres'),3),chuva_f=pm,cape_f=f0('G_cape'),so_v=so,nascer=so-na,por=so-(24-na))
    p=lambda d:np.stack([np.broadcast_to(np.asarray(x,np.float32),(nc,n)) for x in d.values()],-1)
    return dict(e=e,F=F,so=so,j=j,n=n,nc=nc,E=p(E),nE=list(E),X=p(X),nX=list(X),G=p(G),nG=list(G),R=acum(f0('I_rad')),C=acum(fc),U=acum(fu),V=acum(fv),reg=regressores(e))
def regressores(e):
    x1=e; x2=A.media_nan([A.atras(e,1),A.atras(e,2)]); x3=A.media_nan([A.atras(e,i) for i in range(3,7)]); x5=movel(e,24,8); x2=np.where(np.isfinite(x2),x2,x1); return np.nan_to_num(np.stack([x1,x2,x3,x5],-1)).astype(np.float32)
NUC=np.array([1,2,3,2,1.])/3
def tabelas(P,lim,cid=None,lam=300.):
    """prod[k], raft1[k,H], raft5[k,H,5]: regression of e(j+k) on the errors known at j; H = solar hour of j. Only outcomes before lim. Kernel over +-2 h, ridge towards the pooled slope with the weight of `lam` samples."""
    e,so,R=P['e'],P['so'],P['reg']; nc,n=e.shape; m=len(cid) if cid else nc; ci=np.array(cid if cid else range(nc)); S=np.zeros((H,24,5,5)); s=np.zeros((H,24,5)); hj=so.astype(int); v0=float(np.nanmean(e[ci][:,N0:lim]**2))
    for k in range(1,H+1):
        J=np.arange(N0+24,min(lim-k,n-k)); y=e[ci][:,J+k]; ok=np.isfinite(y)&np.isfinite(e[ci][:,J]); r=R[ci][:,J]; x4=np.nan_to_num(e[ci][:,J+k-24]); x=np.concatenate([r[...,:3],x4[...,None],r[...,3:]],-1)[ok].astype(np.float64); y=y[ok]; h=hj[ci][:,J][ok]
        for a in range(5):
            s[k-1,:,a]=np.bincount(h,x[:,a]*y,24)
            for b in range(a,5): S[k-1,:,a,b]=S[k-1,:,b,a]=np.bincount(h,x[:,a]*x[:,b],24)
    prod=s[:,:,0].sum(1)/S[:,:,0,0].sum(1); sm=lambda Z:sum(w*np.roll(Z,d,1) for w,d in zip(NUC,range(-2,3))); Ss,ss=sm(S),sm(s)
    r1=(ss[:,:,0]+lam*v0*prod[:,None])/(Ss[:,:,0,0]+lam*v0); r5=np.zeros((H,24,5)); I=np.eye(5)
    for k in range(H):
        g=np.linalg.solve(S[k].sum(0)+lam*v0*I,s[k].sum(0)+lam*v0*prod[k]*I[0])
        for q in range(24): r5[k,q]=np.linalg.solve(Ss[k,q]+lam*v0*I,ss[k,q]+lam*v0*g)
    return dict(prod=prod.astype(np.float32),raft1=r1.astype(np.float32),raft5=r5.astype(np.float32))
def memoria(P,tb,c,t,h):
    """the three table forecasts of the error at t+h"""
    j=P['j'][c,t]; k=t+h-j; ok=(j>=0)&(k>=1)&(k<=H); jj=np.where(ok,j,0); kk=np.where(ok,k-1,0); q=P['so'][c,jj].astype(int); r=P['reg'][c,jj]; x4=np.nan_to_num(P['e'][c,np.maximum(jj+kk+1-24,0)])
    x=np.concatenate([r[:,:3],x4[:,None],r[:,3:]],1); z=lambda y:np.where(ok,y,0.).astype(np.float32); return dict(prod=z(tb['prod'][kk]*r[:,0]),raft1=z(tb['raft1'][kk,q]*r[:,0]),raft5=z((tb['raft5'][kk,q]*x).sum(1)))
NPAR=['h','k','dF','e_ontem','energia','nuv_media','lin']
def linhas(P,c,t,h,lin,X=None):
    """feature matrix of the own-station tree; X = replacement of the 'other observations' block (permuted control)"""
    v=t+h; j=P['j'][c,t]; ok=j>=0; jj=np.where(ok,j,0); na=lambda y:np.where(ok,y,np.nan).astype(np.float32); d=np.maximum(v-jj,1); on=np.where(ok&(v-24<=j)&(v>=24),P['e'][c,np.maximum(v-24,0)],np.nan)
    par=np.stack([h.astype(np.float32),na(v-jj),na(P['F'][c,v]-P['F'][c,jj]),on,na((P['R'][c,v]-P['R'][c,jj])/1000),na((P['C'][c,v]-P['C'][c,jj])/d),lin],1).astype(np.float32); return np.concatenate([P['E'][c,t],(P['X'] if X is None else X)[c,t],P['G'][c,v],par],1)
def nomes(P): return P['nE']+P['nX']+P['nG']+NPAR
def sorteia(P,lim,frac,semente,cid=None):
    """training rows: every issue hour of the day, valid hour before lim, a random fraction"""
    rng=np.random.default_rng(1000+semente); cs=np.array(cid if cid is not None else range(P['nc'])); t=np.arange(N0+48,lim-1); m=rng.random((len(cs),len(t),H))<frac; a,b,g=np.nonzero(m); c,t,h=cs[a],t[b],g+1; ok=(t+h<lim); c,t,h=c[ok],t[ok],h[ok]; ok=np.isfinite(P['e'][c,t+h]); return c[ok],t[ok],h[ok]
def grade(P,a,b,cid=None):
    cs=np.array(cid if cid is not None else range(P['nc'])); c,t,h=(x.ravel() for x in np.meshgrid(cs,np.arange(a,b),np.arange(1,H+1),indexing='ij')); ok=t+h<P['n']; return c[ok],t[ok],h[ok]
PAR=dict(num_leaves=31,learning_rate=.05,min_data_in_leaf=400); ARV=300
def treina_lote(L):
    """small fits [(X,y,seed)] under ONE shared slot (together about as long as one ordinary fit)"""
    import lightgbm as lgb
    with A.vaga(): return [lgb.train({**A.GBDT,**PAR,'seed':s},lgb.Dataset(X,y),ARV) for X,y,s in L]
# ---------- neighbours of the 4 Brazilian cities
def dist(a,b,c,d):
    a,b,c,d=map(np.radians,(a,b,c,d)); return 6371*2*np.arcsin(np.sqrt(np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2))
def rumo(a,b,c,d):
    a,b,c,d=map(np.radians,(a,b,c,d)); return np.degrees(np.arctan2(np.sin(d-b)*np.cos(c),np.cos(a)*np.sin(c)-np.sin(a)*np.cos(c)*np.cos(d-b)))%360
def rede():
    """station list: 64 INMET + 5 nearby airports + the 4 cities themselves"""
    v=json.load(open(f'{PD}/vizinhos.json')); p=json.load(open(f'{PD}/pontos.json')); ix=[14,15,16,17,18]; la=np.array([x['lat'] for x in v]+[p['lat'][i] for i in ix]+list(A.LAT[:4])); lo=np.array([x['lon'] for x in v]+[p['lon'][i] for i in ix]+list(A.LON[:4])); al=np.array([x['alt'] for x in v]+[np.nan]*9); cod=[x['cod'] for x in v]+[p['estacao'][i] for i in ix]+['SBSP','SBRJ','SBSJ','SBKP']; return cod,la,lo,al,ix
def pressao_fixa(p,T,alt):
    """INMET sea-level pressure was reduced with the measured temperature, which fakes a rise when it cools: undo and redo with 20 C"""
    f=lambda x:np.exp(9.80665*alt[:,None]/(287.05*(x+273.15+.00325*alt[:,None]))); return np.where(np.isfinite(alt)[:,None],p/f(np.where(np.isfinite(T),T,20.))*f(np.full_like(T,20.)),p).astype(np.float32)
def preenche(x,w=2):
    y=x.copy()
    for i in range(1,w+1): y=np.where(np.isfinite(y),y,A.atras(x,i))
    return y
NVIZ=['q50','q50_t3','q_so','q_so_t3','dp3_so','dv_so','sul_so','chuva100','e_outras','q_up_perto','q_up_longe','chuva_up','desloc']
def vizinhos(D,P,delta):
    """[4,n,24,13] neighbour features. q_s = (T_s - its 14-day same-hour mean) - (F_city - its 14-day same-hour mean). Upwind sector: +-45 deg around the forecast 10 m wind averaged over t..t+h."""
    cod,la,lo,al,ix=rede(); O=np.concatenate([D['OBS_vizinhos'],D['OBS_todos'][ix],D['obs'][:4]],0); n=O.shape[1]; T=O[...,0]; pr=pressao_fixa(O[...,5],T,al); _,vs=uv(O[...,2],O[...,3]); an=lambda x:x-mm(x); aT=preenche(an(T)); dp=preenche(an(pr-A.atras(pr,3))); dv=preenche(an(vs)); ch=preenche(O[...,6]); sul=preenche(np.where(np.isfinite(O[...,3]),((O[...,3]>=112.5)&(O[...,3]<=247.5)&(O[...,2]>=1.5)).astype(np.float32),np.where(O[...,2]==0,0,np.nan)).astype(np.float32))
    out=np.full((4,n,H,len(NVIZ)),np.nan,np.float32); t=np.arange(n); lag=lambda x:A.atras(x[None] if x.ndim==1 else x,delta)
    def med(x,s):  # mean over the stations of the set s; needs one
        return np.full(n,np.nan,np.float32) if not s.any() else np.nanmean(x[s],0).astype(np.float32)
    for c in range(4):
        d=dist(A.LAT[c],A.LON[c],la,lo); b=rumo(A.LAT[c],A.LON[c],la,lo); eu=np.array([x==cod[64+5+c] for x in cod]); q=aT-an(P['F'])[c][None]; so_=(b>=180)&(b<270)&(d<250)&~eu; per=(d<50)&~eu; p100=(d<100)&~eu; f=[]
        a=med(q,per); f+=[a,a-A.atras(a[None],3)[0]]; a=med(q,so_); f+=[a,a-A.atras(a[None],3)[0],med(dp,so_),med(dv,so_),med(sul,so_),med(ch,p100)]; ou=[k for k in((1,2,3) if c==0 else (0,2,3) if c==1 else (0,3) if c==2 else (0,2)) if not(c==0 and k==1)]; f.append(np.nanmean(preenche(P['e'][ou]),0).astype(np.float32))
        for i,x in enumerate(f): out[c,:,:,i]=lag(x)[0][:,None]
        S=[]  # sector means for 16 wind directions
        for w in range(16): up=np.abs((b-22.5*w+180)%360-180)<=45; S.append([lag(med(q,up&p100))[0],lag(med(q,up&(d>=100)&(d<250)&~eu))[0],lag(med(ch,up&(d<250)&~eu))[0]])
        S=np.array(S,np.float32)
        for h in range(1,H+1):
            tt=t[:n-h]; a0=np.maximum(tt-1,0); u=(P['U'][c,tt+h]-P['U'][c,a0])/(h+1); v=(P['V'][c,tt+h]-P['V'][c,a0])/(h+1); wd=np.degrees(np.arctan2(-u,-v))%360; w=np.round(wd/22.5).astype(int)%16; out[c,tt,h-1,9:12]=S[w,:,tt]; out[c,tt,h-1,12]=np.hypot(u,v)*h*3.6
    return out
# ---------- scores
def arr(nc=14): return np.full((nc,17544-T0,H),np.nan,np.float32)
def perdas(P,pred,cid=range(14),passo=3):
    """absolute error [city,issue hour,h] of base+pred, NaN where not scored; passo=3: issue hours 00,03,...,21"""
    n=P['n']; cs=list(cid); t=np.arange(T0,n); L=np.full((len(cs),n-T0,H),np.nan,np.float32)
    for h in range(1,H+1): v=t+h; g=v<n; L[:,g,h-1]=np.abs(P['e'][cs][:,v[g]]-pred[:,g,h-1])
    L[:,(t%passo)!=0]=np.nan; return L
FX={'1-3':slice(0,3),'1-6':slice(0,6),'7-12':slice(6,12),'13-24':slice(12,24),'1-12':slice(0,12),'1-24':slice(0,24)}
def compara(la,lb,cid=None,fx=('1-3','1-6','7-12','13-24','1-24')): return {k:A.ganho(la[...,FX[k]],lb[...,FX[k]],cid=cid) for k in fx}
def curto(g): return f"{g['ganho']:+.2f}% [{g['ic95'][0]:+.2f},{g['ic95'][1]:+.2f}] cid {g['cidades_melhoram']:.2f} bl {g['blocos_melhoram']:.2f} ({g['perda_a']:.4f}->{g['perda_b']:.4f})"
