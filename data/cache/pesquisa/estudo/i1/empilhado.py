"""H-C1, mean part, stacked test: can ANY correction learned on the change itself improve the difference of two corrected forecasts? Target = r(h)-r(partner), i.e. observed change minus difference of v3_visto forecasts.
Inputs = the 29 error-size inputs at h, the same weather inputs' change over k hours, the difference forecast itself, the two last known signed errors. Small trees (300 x 15 leaves), out of sample blocks, 3 seeds. Negative control: same with the non-calendar inputs permuted across days."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/i1')
from comum import *; import json,time
F=base('v3_visto'); o=np.load(f'{A.R}/explora/obs.npy')[...,0]; X=np.load(f'{DIR}/X_v3.npy'); r=o[...,None]-F; nc,n,nl,nk=X.shape; h=np.arange(n); f3=np.broadcast_to(ralo(n)[None,:,None],(nc,n,nl)); H=np.broadcast_to(h[None,:,None],(nc,n,nl)); t0=time.time(); out={}
par=lambda x,k,l,known=np.nan:A.atras(x[:,:,l],k) if k<24 else (A.atras(x[:,:,l-1],24) if l else np.full(x[:,:,0].shape,known,np.float32))
for k in(1,3,6,24):
    rp=np.stack([par(r,k,l,0.) for l in range(nl)],2); fp=np.stack([par(F,k,l) if not(k==24 and l==0) else A.atras(o,24) for l in range(nl)],2); y=r-rp; dF=F-fp   # observed change - forecast change; lead 1 at 24 h: partner is the known observation
    ex=[dF]+[np.stack([X[:,:,l,j]-(par(X[...,j],k,l) if not(k==24 and l==0) else A.atras(X[:,:,0,j],24)) for l in range(nl)],2) for j in(8,13,16,18,20)]; ex+=[np.stack([A.atras(r[:,:,l],24*(l+1)) for l in range(nl)],2),np.stack([janela(r[...,l],24*(l+1),24,8)[0] for l in range(nl)],2),np.stack([janela(r[...,l],24*(l+1),168,48)[0] for l in range(nl)],2)]
    Z=np.concatenate([X,np.stack(ex,-1).astype(np.float32)],-1); Zp=Z.copy(); Zp[...,8:]=A.permuta_dias(Z[...,8:],semente=5); L={}
    for nome,ZZ in(('stack',Z),('perm',Zp)):
        P=np.zeros((nc,n,nl),np.float32); W=ZZ.reshape(-1,ZZ.shape[-1])
        for sd in(1,2,3):
            for a,b in BL:
                m=np.isfinite(y)&f3&(H>=H0+48)&(H<a-A.EMBARGO)
                with A.vaga(): g=ajusta(W,y.reshape(-1),m.reshape(-1),{},sd)
                s=((H>=a)&(H<b)).reshape(-1); P.reshape(-1)[s]+=g.predict(W[s],num_threads=NAC['num_threads'])/3
        L[nome]=np.abs(y-P)
    te=slice(T0,FIM); L0=np.abs(y); raw=None; e={}
    for nome in('stack','perm'): g=A.ganho(L0[:,te],L[nome][:,te]); gb=A.ganho(L0[:,te],L[nome][:,te],cid=range(4)); e[nome]=dict(todas=g['ganho'],ic=g['ic95'],cid=g['cidades_melhoram'],blocos=g['blocos_melhoram'],brasil=gb['ganho'],ic_br=gb['ic95'],por_antecedencia=[A.ganho(L0[:,te,l:l+1],L[nome][:,te,l:l+1])['ganho'] for l in range(3)])
    e['mae_dif']=[round(porcidade(L0[:,te,l]),4) for l in range(3)]; e['mae_persist']=[round(porcidade(np.abs((o-A.atras(o,k))[:,te])),4)]; out[k]=e; print(k,f'{time.time()-t0:.0f}s',json.dumps(e),flush=True); json.dump(out,open(f'{DIR}/empilhado.json','w'))
