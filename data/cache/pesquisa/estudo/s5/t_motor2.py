# olhar adiante: trocar tudo que foi observado depois da emissao (hora h0-L) nao pode mudar nenhum atributo da hora h0; o mesmo para previsoes validas depois de h0
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')); import motor2 as M2,motor as M,piscina as Q,arnes as A,numpy as np
J=Q.info(); ix=np.flatnonzero(J['usa'])[[3,150,400]]; Z,O=M2.camada('explora_pool',ix); n=5000; Z={k:np.array(v[:,:n]) for k,v in Z.items()}; O=O[:,:n]; la,lo=J['lat'][ix],J['lon'][ix]
for v in('temp','dew','ws','gust','u','v'):
    pr=M.prior(M.somas(v),J['usa'],A.hora(2025,2,1)) if v!='temp' else M.prior(dict(np.load(f'{A.R}/explora_pool/somas.npz')),J['usa'],A.hora(2025,2,1))
    for L in(24,72):
        X,N,an,esc,_,_=M2.atributos(v,Z,la,lo,O,pr,L,0.); h0=4000; O2=O.copy(); O2[:,h0-L+1:]=np.where(np.isfinite(O2[:,h0-L+1:]),O2[:,h0-L+1:]+7,3.); X2,_,an2,*_=M2.atributos(v,Z,la,lo,O2,pr,L,0.); ok1=np.array_equal(X[:,:h0+1],X2[:,:h0+1],equal_nan=True) and np.array_equal(an[:,:h0+1],an2[:,:h0+1],equal_nan=True); muda=not np.array_equal(X[:,h0+1:],X2[:,h0+1:],equal_nan=True)
        Z3={k:x.copy() for k,x in Z.items()}; [Z3[k].__setitem__((slice(None),slice(h0+1,None)),Z3[k][:,h0+1:]*1.3+2) for k in Z3]; X3,_,an3,*_=M2.atributos(v,Z3,la,lo,O,pr,L,0.); ok2=np.array_equal(X[:,:h0+1],X3[:,:h0+1],equal_nan=True); ruins=[N[i] for i in range(X.shape[-1]) if not np.array_equal(X[:,:h0+1,i],X2[:,:h0+1,i],equal_nan=True)]; print(v,L,'observacao futura nao entra:',ok1,'| muda depois:',muda,'| previsao futura nao entra:',ok2,ruins); assert ok1 and ok2 and muda
