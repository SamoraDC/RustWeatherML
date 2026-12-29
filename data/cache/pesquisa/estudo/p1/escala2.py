"""H-P3 part 3. (a) upper bound with trees (LightGBM gamma regression of |e|, 3 seeds, quantile factors from alternate-week cross-fitting) with and without the candidates;
(b) station-free scale model: hour, season, lead + own20 (the station's own error size) + small set, at seen cities (against the station model) and at cities whose group is left out, on the errors of agn_fora;
(c) day 3: own-hour jump F3-F4 (exists for SP, Rio, SJC only) against the substitute used elsewhere (F2-F3 of the hour 24 h before)."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1')
from tamanho import *
import lightgbm as lgb
SM=sys.argv[1].split(',') if len(sys.argv)>1 else ['spread','cape','timing','own20','jump']; R={}; J=lambda q:[NQ.index(x) for x in q]
e=o[...,None]-np.load(A.AQUI+'/base/v3_visto.npy'); X=np.load(P1+'/_x_v3_visto.npy'); Xb=base_x(); B0=passeia(Xb,None,e)[:2]; Xa=base_x(False); Bs=passeia(Xb,X[...,J(SM)],e)[:2]
# (b) seen
a1=passeia(Xa,X[...,J(['own20'])],e)[:2]; R['seen_agnostic_own20']=compara('SEEN no station: +own20',e,B0,a1); a2=passeia(Xa,X[...,J(sorted(set(SM)|{'own20'}))],e)[:2]; R['seen_agnostic_small']=compara('SEEN no station: small+own20',e,B0,a2); R['small_station']=compara('small set with station',e,B0,Bs,reg=False)
# (b) unseen
ef=o[...,None]-np.load(A.AQUI+'/base/agn_fora.npy'); Xf=np.load(P1+'/_x_agn_fora.npy')
def fora(ix):
    s=np.full(ef.shape,np.nan,np.float32); Q=np.full((*ef.shape,len(QL)),np.nan,np.float32)
    for g in A.GRUPOS:
        f=set(g)|({0,2,3} if set(g)&{0,2,3} else set())|({10,11,12} if set(g)&{10,12} else set()); q=passeia(Xa,None if ix is None else Xf[...,ix],ef,treino_c=[c for c in range(14) if c not in f]); s[g]=q[0][g]; Q[g]=q[1][g]
    return s,Q
F0=fora(None); cob=lambda sQ:np.nanmean(notas(ef,*sQ)[2][:,H1:],(1,2)); R['unseen']={}
for nome,v in(('own20',['own20']),('model quantities only',[q for q in SM if q!='own20']),('small+own20',sorted(set(SM)|{'own20'}))):
    q=fora(J(v)); R['unseen'][nome]=compara('UNSEEN '+nome,ef,F0,q,extra=dict(vars=v)); c=cob(q); R['unseen'][nome]['cover_sd']=round(float(c.std()),4); print('   coverage by city',c.round(2),'SD',c.std().round(3),'| without',cob(F0).round(2),'SD',cob(F0).std().round(3))
json.dump(R,open(P1+'/escala2.json','w'),indent=1)
# (c)
from parciais import ranks,momentos,corr,parcial,NW as NW2
F3=limpa(np.load(A.R+'/explora/T.npy')[:3,:,2]-np.load(A.R+'/explora/TL.npy')[:3,:,0]); j3=np.full((14,n,3),np.nan,np.float32); j3[:3,:,2]=np.log(np.maximum(np.sqrt(np.nanmean(F3**2,-1)),.05)); sub=X[...,NQ.index('jump')]; Y=np.stack([np.abs(e),j3,sub,X[...,NQ.index('spread')]],-1); Y[:,:,:2]=np.nan; Y[3:]=np.nan; Z,Wt=ranks(Y); M,N=momentos(Z,Wt); C=corr(M,N,pesos(NW2,1000,3),[0,1,2])[:,2]; pc,_=parcial(C); R['jump_day3']=dict(own_hour=pt(C[:,0,1]),substitute=pt(C[:,0,2]),partial_own=pt(pc[:,0]),partial_substitute=pt(pc[:,1])); print('day 3 jump, SP/RJ/SJC: rank corr with |e|',R['jump_day3'])
# (a)
city=np.broadcast_to(np.arange(14)[:,None,None],e.shape); le=np.broadcast_to(np.arange(3),e.shape); f3=lambda x:np.broadcast_to(x[:,:,None],e.shape); V0=np.stack([f3(np.sin(w*so/24)),f3(np.cos(w*so/24)),f3(so),f3(np.sin(w*es)),f3(np.cos(w*es)),le,city],-1).astype(np.float32); par=dict(objective='gamma',num_leaves=31,min_data_in_leaf=500,metric='None')
def arv(V,sem):
    s=np.zeros(e.shape); Q=np.zeros((*e.shape,len(QL)),np.float32); ok=np.isfinite(e); ae=np.abs(e)+.02; hw=np.broadcast_to((hh//168)[None,:,None],e.shape)
    for a,b in Bt:
        tr=ok&((hh>=H0)&(hh<a-A.EMBARGO)&(hh%3==0))[None,:,None]; te=ok&((hh>=a)&(hh<b))[None,:,None]
        for se in sem:
            p={**par,'seed':se}; st=A.treina(V,ae,tr,p,250).predict(V[te],num_threads=6); z=[];lz=[]
            for k in(0,1): t1=tr&(hw%2==k); t2=tr&(hw%2!=k); z.append(e[t2]/A.treina(V,ae,t1,p,250).predict(V[t2],num_threads=6)); lz.append(le[t2])
            z=np.concatenate(z); lz=np.concatenate(lz); qz=np.stack([np.quantile(z[lz==l],QL) for l in range(3)]); s[te]+=st/len(sem); Q[te]+=(qz[le[te]]*st[:,None]/len(sem)).astype(np.float32)
    m=np.zeros(e.shape,bool); m[:,H1:]=ok[:,H1:]; return np.where(m,s,np.nan),np.where(m[...,None],Q,np.nan)
T0=arv(V0,(1,2,3)); R['trees_base']=compara('TREES baseline inputs',e,B0,T0); T1=arv(np.concatenate([V0,X],-1),(1,2,3)); R['trees_all']=compara('TREES + 13 candidates',e,B0,T1); R['trees_vs_small']=compara('TREES all against small GLM',e,Bs,T1,reg=False); json.dump(R,open(P1+'/escala2.json','w'),indent=1)
