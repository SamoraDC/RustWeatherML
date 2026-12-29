"""Rounding of the truth (METAR = whole degrees outside the US, whole Fahrenheit in the US, tenths in Oslo).
Rules compared: raw (report as is), dith (expected score over the rounding cell), equi (forecast quantiles rounded to the station's own grid, then the ordinary score: exact, because quantiles are equivariant under rounding)."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/i1')
from medidas import *; import json
F=base('v3_visto')[:,T0:FIM]; y=np.load(f'{A.R}/explora/obs.npy')[:,T0:FIM,0][...,None]; F=np.where(np.isfinite(y),F,np.nan); out={}; W=CEL_ARR; INT=[c for c in range(14) if W[c]==1]; FINO=[4,5,8]
arr=lambda x:np.floor(x+.5); grade=lambda x,w:np.round(x/w)*w
def regra(y,q,regra,w):
    """is80, is95, crps, cover80 under a rule; w scalar cell"""
    if regra=='equi': q=grade(q,w); y=grade(y,w)
    ww=w if regra=='dith' else None; return dict(is80=is_(y,q[...,I10],q[...,I90],.2,ww),is95=is_(y,q[...,I025],q[...,I975],.05,ww),crps=crps(y,q[...,IQS],ww),c80=cob(y,q[...,I10],q[...,I90],ww),c95=cob(y,q[...,I025],q[...,I975],ww))
Q={k:np.sort(np.load(f'{DIR}/q_{k}.npy')+F[...,None],-1) for k in('A','C1')}
# 1. does each rule recover, from whole-degree truth, what the fine truth says? (Oslo tenths, New York and Los Angeles whole F)
T={}
for c in FINO:
    yf=y[c:c+1]; yr=arr(yf); d={'mae_fino':float(np.nanmean(abs(yf-F[c:c+1]))),'mae_inteiro':float(np.nanmean(abs(yr-F[c:c+1])))}
    for nome,yy,re in(('fino',yf,'raw'),('int_raw',yr,'raw'),('int_dith',yr,'dith'),('int_equi',yr,'equi')):
        L={k:regra(yy,Q[k][c:c+1],re,1.) for k in Q}; d[nome]={v:[round(float(np.nanmean(L[k][v])),4) for k in Q] for v in L['A']}; d[nome]['ganho C1/A %']={v:round(100*(1-float(np.nanmean(L['C1'][v]))/float(np.nanmean(L['A'][v]))),2) for v in('is80','is95','crps')}
    # snapping trick on artificially rounded truth, judged by the fine truth
    q=Q['C1'][c:c+1]; lo,hi=np.ceil(q[...,I10]),np.floor(q[...,I90]); mei=arr((q[...,I10]+q[...,I90])/2); ruim=lo>hi; lo,hi=np.where(ruim,mei,lo),np.where(ruim,mei,hi); f=lambda yy,l,h,w=None:float(np.nanmean(is_(yy,l,h,.2,w)))
    d['encaixe % (raw inteiro, dith inteiro, fino)']=[round(100*(1-f(yr,lo,hi)/f(yr,q[...,I10],q[...,I90])),2),round(100*(1-f(yr,lo,hi,1.)/f(yr,q[...,I10],q[...,I90],1.)),2),round(100*(1-f(yf,lo,hi)/f(yf,q[...,I10],q[...,I90])),2)]; T[A.CID[c]]=d; print(A.CID[c],json.dumps(d))
out['estacoes_finas']=T
# 2. the snapping trick on the 11 whole-degree stations
q=Q['C1']; lo,hi=np.ceil(q[...,I10]),np.floor(q[...,I90]); mei=arr((q[...,I10]+q[...,I90])/2); ruim=lo>hi; lo,hi=np.where(ruim,mei,lo),np.where(ruim,mei,hi); s={}
for nome,w in(('raw',None),('dith',1.)):
    g=A.ganho(is_(y,q[...,I10],q[...,I90],.2,w),is_(y,lo,hi,.2,w),cid=INT); s[nome]=[g['ganho'],g['ic95']]
s['cobertura raw antes/depois']=[round(float(np.nanmean(cob(y,q[...,I10],q[...,I90])[INT])),4),round(float(np.nanmean(cob(y,lo,hi)[INT])),4)]; s['largura']=[round(float(np.nanmean((q[...,I90]-q[...,I10])[INT])),3),round(float(np.nanmean(np.where(np.isfinite(y),hi-lo,np.nan)[INT])),3)]
qr=arr(q); g1=A.ganho(crps(y,q[...,IQS]),crps(y,qr[...,IQS]),cid=INT); g2=A.ganho(crps(y,q[...,IQS],1.),crps(y,qr[...,IQS],1.),cid=INT); s['crps com quantis arredondados: raw, dith']=[g1['ganho'],g1['ic95'],g2['ganho'],g2['ic95']]; m1=A.ganho(np.abs(y-F),np.abs(y-arr(F)),cid=INT); s['MAE arredondando a previsao: ganho aparente']=[m1['ganho'],m1['ic95']]; out['encaixe_11']=s; print('encaixe nas 11 inteiras',json.dumps(s))
# 2b. the right transformation: every quantile (and the point forecast) rounded to the NEAREST value of the report grid
v={}; lr,hr=arr(q[...,I10]),arr(q[...,I90]); g=A.ganho(is_(y,q[...,I10],q[...,I90],.2),is_(y,lr,hr,.2),cid=INT); v['11 inteiras: ganho aparente is80 (raw)']=[g['ganho'],g['ic95']]; l5,h5=arr(q[...,I025]),arr(q[...,I975]); g=A.ganho(is_(y,q[...,I025],q[...,I975],.05),is_(y,l5,h5,.05),cid=INT); v['is95']=[g['ganho'],g['ic95']]; v['cobertura fechada']=round(float(np.nanmean(cob(y,lr,hr)[INT])),4)
for c in FINO:
    qq=Q['C1'][c:c+1]; yf=y[c:c+1]; yr=arr(yf); ff=F[c:c+1]; l,h=arr(qq[...,I10]),arr(qq[...,I90]); m=lambda x:float(np.nanmean(x)); a0,b0=m(is_(yf,qq[...,I10],qq[...,I90],.2)),m(is_(yr,qq[...,I10],qq[...,I90],.2))
    v[A.CID[c]]=dict(is80_ganho_com_verdade_inteira=round(100*(1-m(is_(yr,l,h,.2))/b0),2),is80_ganho_com_verdade_fina=round(100*(1-m(is_(yf,l,h,.2))/a0),2),mae_fina=round(m(abs(yf-ff)),4),mae_inteira_raw=round(m(abs(yr-ff)),4),mae_inteira_equi=round(m(abs(yr-arr(ff))),4),mae_fina_prev_arredondada=round(m(abs(yf-arr(ff))),4))
FA=np.load(f'{BASE}/media.npy')[:,T0:FIM]; FA=np.where(np.isfinite(y),FA,np.nan); an=np.load(f'{BASE}/ancora.npy')[:,T0:FIM]; an=np.where(np.isfinite(y),an,np.nan); e=lambda f:A.ganho(np.abs(y-FA),np.abs(y-f),cid=INT)['ganho']; e2=lambda f:A.ganho(np.abs(y-arr(FA)),np.abs(y-arr(f)),cid=INT)['ganho']; v['ganho de MAE sobre a media bruta nas 11 inteiras, raw / equi']=dict(v3=[e(F),e2(F)],ancora=[e(an),e2(an)]); mm=lambda x:round(porcidade(x[INT]),4); v['MAE 11 inteiras raw / equi']=dict(media=[mm(abs(y-FA)),mm(abs(y-arr(FA)))],v3=[mm(abs(y-F)),mm(abs(y-arr(F)))]); out['arredondar_certo']=v; print('arredondar ao mais proximo',json.dumps(v))
# 3. gain C1 vs A under the three rules, all cities on their own grid
G={}
for re in('raw','dith','equi'):
    L={}
    for k in Q:
        z=[regra(y[c:c+1],Q[k][c:c+1],re,W[c]) for c in range(14)]; L[k]={v:np.concatenate([a[v] for a in z]) for v in z[0]}
    G[re]={v:(lambda a,b:[a['ganho'],a['ic95'],b['ganho'],b['ic95'],a['perda_a'],a['perda_b']])(A.ganho(L['A'][v],L['C1'][v]),A.ganho(L['A'][v],L['C1'][v],cid=range(4))) for v in('is80','is95','crps')}; G[re]['cobertura C1 80/95, A 80/95']=[round(porcidade(L['C1'][v]),4) for v in('c80','c95')]+[round(porcidade(L['A'][v]),4) for v in('c80','c95')]; print('regra',re,json.dumps(G[re]))
out['regras']=G
# 4. band for the true temperature: naive quantiles from rounded truth against rounding-corrected ones, judged on fine truth (same station, calibration rounded on purpose)
y0=np.load(f'{A.R}/explora/obs.npy')[...,0][...,None]; F0=base('v3_visto'); D={}
def npmle(lo,hi,it=40,g=np.arange(-9,9.01,.05)):
    """interval-censored maximum likelihood (EM) on a grid; returns quantile function"""
    i=np.searchsorted(g,lo); j=np.maximum(np.searchsorted(g,hi),i+1); i,j=np.clip(i,0,len(g)-1),np.clip(j,1,len(g)); p=np.full(len(g),1/len(g))
    for _ in range(it): cu=np.concatenate([[0],np.cumsum(p)]); mass=np.maximum(cu[j]-cu[i],1e-12); inc=np.zeros(len(g)+1); np.add.at(inc,i,1/mass); np.add.at(inc,j,-1/mass); p=p*np.cumsum(inc)[:-1]/len(lo); p=np.convolve(np.pad(p,1,mode='edge'),[.25,.5,.25],'valid'); p/=p.sum()
    return lambda ps:np.interp(ps,np.cumsum(p),g+.025)
for c in FINO:
    acc=[]
    for a,b in BL:
        S=np.load(f'{DIR}/sfull_{a}.npy')[c] if os.path.exists(f'{DIR}/sfull_{a}.npy') else None
        if S is None: continue
        tr=slice(H0,a-A.EMBARGO); f,s1,yf=F0[c,tr],S[tr],arr(y0[c,tr]); m=np.isfinite(f)&np.isfinite(s1)&np.isfinite(yf); z=((yf-f)/s1)[m]; h=(.5/s1)[m]; Qn=np.quantile(z,PS); Qd=npmle(z-h,z+h)(PS); vz=np.var(z); Qs=Qn*np.sqrt(max(.5,1-np.mean(h**2)/3/vz)); te=slice(a,b); f,s1,yt=F0[c,te],S[te],y0[c,te]; r1=(yt-f)/s1; r2=(arr(yt)-f)/s1
        acc.append([[float(np.nanmean(np.where(np.isfinite(x),(x>=q[i])&(x<=q[j]),np.nan))) for x in(r1,r2) for i,j in((I10,I90),(I025,I975))]+[float(q[I90]-q[I10])] for q in(Qn,Qd,Qs)])
    if acc: m=np.mean(acc,0).round(4); D[A.CID[c]]={n:dict(cob80_fino=v[0],cob95_fino=v[1],cob80_inteiro=v[2],cob95_inteiro=v[3],largura_z=v[4]) for n,v in zip(('ingenuo','npmle','sheppard'),m.tolist())}; print('calibrar com inteiros',A.CID[c],json.dumps(D[A.CID[c]]))
out['temperatura_verdadeira']=D; json.dump(out,open(f'{DIR}/arredonda.json','w'),default=float)
