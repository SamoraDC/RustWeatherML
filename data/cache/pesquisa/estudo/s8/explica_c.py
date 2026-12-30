"""Why does the shuffled-target control show +1.4 %? Shuffling days inside station x month keeps the station's mean error by hour of the day. Predictor with only that: shrunk running mean per station x 3-h slot, days <= D-2 (year 2 only)."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')); import arnes as A,numpy as np
z=np.load('s8/controles_temp_s1.npz'); y,m=z['Ye'],z['Me']>0; cel=np.load('s8/p_temp_base_s1.npz')['cel']; W=y.shape[1]//7
def g(n,p,y=y):
    ok=m&np.isfinite(p); f=lambda e:np.where(ok,e,0.)[:,:W*7].reshape(len(e),W,-1).sum(2); r=A.ganho_pool(f(np.abs(y)),f(np.abs(y-p)),cel); print(f"{n}: {r['ganho']:+.2f}% {r['ic']}")
S=np.cumsum(np.where(m,y,0),1); N=np.cumsum(m,1); a=lambda x:np.concatenate([np.zeros_like(x[:,:2]),x[:,:-2]],1)
for k in(10,30,60): g(f'media corrida por estacao x hora, encolhida k={k}',a(S)/(a(N)+k))
g('modelo treinado com alvo embaralhado',z['embaralha'])
s=np.random.default_rng(0).choice([-1.,1.],size=(*y.shape[:2],1)); ys=y*s; S=np.cumsum(np.where(m,ys,0),1); g('mesma media corrida com o sinal de cada dia sorteado (nao pode ganhar)',a(S)/(a(N)+30),ys)
