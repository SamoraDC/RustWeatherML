"""Frozen interval recipe of study i1. One small forest for the SIZE of the error, one pooled quantile vector, a handful of numbers. Self-contained apart from comum.py.
    rec = treina_receita(X, r, ate)         X[city,hour,lead,k] issue-time inputs (no identity), r = observed - forecast (out of sample!), uses only hours < ate
    s   = escala(rec, X)                    expected |error|, C
    q   = F[...,None] + s[...,None]*rec['q']            quantiles at levels PS2
    whole-day band = F + s*k*[q10,q90], k = rec['k80'][lead] or rec['k95'][lead]
    change over k h = F1-F2 + sqrt(s1^2+s2^2-2*rho[k]*s1*s2)*q
    P(T <= limit) = interp((limit + half cell - F)/s, q, PS2)
    daily max/min = own centre + s(at the forecast's peak/trough hour)*rec['ext'][name][lead]
    own station factor (city not in training) = fator(rec, z)"""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/i1')
from comum import *; import json
PS2=np.array([.0005,.001,.0025,.005,.01,.025,*np.round(np.arange(.05,.951,.05),2),.975,.99,.995,.9975,.999,.9995]); J=lambda p:int(np.argmin(abs(PS2-p)))
def treina_receita(X,r,ate,desde=H0,seeds=(1,2,3),folds=4,lat=A.LAT,lon=A.LON):
    nc,n,nl,nk=X.shape; H=np.broadcast_to(np.arange(n)[None,:,None],(nc,n,nl)).reshape(-1); f3=np.broadcast_to(ralo(n)[None,:,None],(nc,n,nl)).reshape(-1); W=X.reshape(-1,nk); y=np.abs(r).reshape(-1); v=np.isfinite(y)&f3&(H>=desde)&(H<ate); oof=np.zeros(nc*n*nl,np.float32); mods=[]
    for sd in seeds:
        with A.vaga():
            P=np.full(len(H),np.nan,np.float32)
            for i,j,g in dobras(desde,ate,folds): m=ajusta(W,y,v&((H<i-g)|(H>=j+g)),{},sd); s=(H>=i)&(H<j); P[s]=m.predict(W[s],num_threads=NAC['num_threads'])
            mods.append(ajusta(W,y,v,{},sd))
        oof+=np.maximum(P,.15)/len(seeds)
    so=oof.reshape(nc,n,nl); z=r/so; ok=np.isfinite(z); rec=dict(modelos=mods,q=np.quantile(z[ok],PS2),m_abs_z=float(np.abs(z[ok]).mean())); off=np.round(np.asarray(lon)/15).astype(int); nd=n//24
    zd=np.full((nc,nd,24,nl),np.nan,np.float32); hd=np.zeros((nc,nd),int)
    for c in range(nc):
        for D in range(nd):
            i=24*D-off[c]
            if i>=desde and i+24<=ate: zd[c,D]=z[c,i:i+24]
    rec['rho']={}
    for k in range(1,25): u,w=z[:,k:],z[:,:-k]; m=np.isfinite(u)&np.isfinite(w); rec['rho'][k]=round(float(np.corrcoef(u[m],w[m])[0,1]),3)
    q10,q90=rec['q'][J(.1)],rec['q'][J(.9)]; M=np.where(np.isfinite(zd).sum(2)>=22,np.nanmax(np.where(zd>=0,zd/q90,zd/q10),2),np.nan); rec['k80']=[round(float(np.nanquantile(M[...,l],.8)),3) for l in range(nl)]; rec['k95']=[round(float(np.nanquantile(M[...,l],.95)),3) for l in range(nl)]
    az=np.abs(z)/rec['m_abs_z']; num=den=0.
    for l in range(nl): f=janela(az[...,l],24*(l+1),720,120)[0]; m=np.isfinite(f)&np.isfinite(az[...,l]); num+=((f[m]-1)*(az[...,l][m]-1)).sum(); den+=((f[m]-1)**2).sum()
    b=float(np.clip(num/den,.05,.98)); rec['kappa_h']=round(720*(1-b)/b,0); rec['so']=so; rec['zd']=zd; return rec
def escala(rec,X): W=X.reshape(-1,X.shape[-1]); return np.mean([np.maximum(m.predict(W,num_threads=NAC['num_threads']),.15) for m in rec['modelos']],0).reshape(X.shape[:-1]).astype(np.float32)
def fator(rec,z,lead):
    """z[city,hour] recent r/s of one lead -> factor known at issue of lead index `lead`"""
    f,q=janela(np.abs(z)/rec['m_abs_z'],24*(lead+1),720,24); return np.where(np.isfinite(f),(np.nan_to_num(f)*q+rec['kappa_h'])/(q+rec['kappa_h']),1.)
if __name__=='__main__':
    from medidas import *; F=base('v3_visto'); o=np.load(f'{A.R}/explora/obs.npy')[...,0]; r=o[...,None]-F; X=np.load(f'{DIR}/X_v3.npy'); a,b=BL[-1]; rec=treina_receita(X,r,a-A.EMBARGO); s=escala(rec,X[:,a:b]); q=F[:,a:b][...,None]+s[...,None]*rec['q']; y=o[:,a:b][...,None]; ref=np.sort(np.load(f'{DIR}/q_C1.npy')[:,a-T0:b-T0]+F[:,a:b][...,None],-1)
    print('check on the last block: IS80 recipe',round(porcidade(is_(y,q[...,J(.1)],q[...,J(.9)],.2)),4),'study C1',round(porcidade(is_(y,ref[...,I10],ref[...,I90],.2)),4),'| coverage',round(porcidade(cob(y,q[...,J(.1)],q[...,J(.9)])),4),round(porcidade(cob(y,ref[...,I10],ref[...,I90])),4))
    # frozen on the whole explore tier
    rec=treina_receita(X,r,FIM); zd=rec['zd']; nd=zd.shape[1]; pal=[np.concatenate([zd[c,D,:,0],zd[c,D+1,:,1],zd[c,D+2,:,2]]) for c in range(14) for D in range(nd-2)]; pal=np.array([p for p in pal if np.isfinite(p).all()]); rng=np.random.default_rng(2026); L=np.clip(np.round(pal[rng.choice(len(pal),100,replace=False)]*20),-127,127).astype(np.int8); np.save(f'{DIR}/receita_caminhos_i8.npy',L)
    # daily extremes: centre = extreme of the hourly forecast + city x lead median offset; width = scale at that hour x pooled vector
    ext={'max':[],'min':[]}; off=np.round(A.LON/15).astype(int); S=rec['so']; QX=[.025,.1,.5,.9,.975]
    for nome,sg in(('max',1),('min',-1)):
        for l in range(3):
            U=[]
            for c in range(14):
                e=[]; w=[]
                for D in range(H0//24+1,nd-1):
                    i=24*D-off[c]; yy,ff,ss=o[c,i:i+24],F[c,i:i+24,l],S[c,i:i+24,l]; m=np.isfinite(yy)&np.isfinite(ff)&np.isfinite(ss)
                    if len(yy)<24 or m.sum()<(17 if c==2 else 22): continue
                    h=np.flatnonzero(m)[(sg*ff[m]).argmax()]; e.append(sg*np.max(sg*yy[m])-ff[h]); w.append(ss[h])
                e,w=np.array(e),np.array(w); U.append((e-np.median(e))/w)
            ext[nome].append([round(float(x),3) for x in np.quantile(np.concatenate(U),QX)])
    for i,m in enumerate(rec['modelos']): m.save_model(f'{DIR}/receita_escala_s{i+1}.txt')
    T=dict(niveis=PS2.tolist(),q=[round(float(x),4) for x in rec['q']],m_abs_z=round(rec['m_abs_z'],4),k80=rec['k80'],k95=rec['k95'],rho=rec['rho'],kappa_h=rec['kappa_h'],ext_niveis=QX,ext=ext,entradas='comum.atributos, 29 inputs',treinado_ate='2026-01-31 23 UTC (explore tier)',folhas=int(sum(t['num_leaves'] for t in rec['modelos'][0].dump_model()['tree_info']))); json.dump(T,open(f'{DIR}/receita_tabelas.json','w'),indent=0); print(json.dumps(T))
