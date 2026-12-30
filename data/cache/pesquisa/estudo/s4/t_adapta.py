# a media do prior migra para o valor certo quando os dados do outro prazo vem de outra media?
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')); import kalman as K,numpy as np
rng=np.random.default_rng(5); S,H,p=13,24*364,6; X=rng.normal(size=(S,H,p)).astype(np.float32); X[...,0]=1; b0=np.zeros(p); b1=np.array([.6,-.4,.3,0,0,.2]); S0=np.eye(p)*.09; d=rng.normal(size=(S,p))*.3; e=(np.einsum('shp,sp->sh',X,b1+d)+rng.normal(size=(S,H))).astype(np.float32); M,c,q,n,_=K.somas(X,e,phi=0.); f=lambda x:x.reshape(-1,*x.shape[2:]); pr=dict(b0=b0,S0=S0,R0=1.,phi=0.)
for k in(1.,10.,1000.): print(k,K.adapta(pr,f(M),f(c),f(q),f(n),k)['b0'].round(2))
print('verdade da amostra',(b1+d.mean(0)).round(2))
