import sys; sys.path[:0]=['/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo','/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/o1']
from comum import *
import time
D=dados(viz=True); n0=N0-600; n1=N0+24*110; ti=time.time()
# short window around the start of the base so that the test is quick: keep all arrays aligned
S={k:v[:,n0:n1].copy() for k,v in D.items()}; import comum; rng=np.random.default_rng(0); tb=dict(prod=rng.random(24).astype(np.float32),raft1=rng.random((24,24)).astype(np.float32),raft5=rng.normal(size=(24,24,5)).astype(np.float32))
t0=600+24*70+5
def f(d,delta,quais=('prop','viz'),ts=range(t0-40,t0+30)):
    P=prepara(d,delta); ts=np.array(list(ts)); n=P['n']; L=[]
    if 'prop' in quais:
        c,t,h=(x.ravel() for x in np.meshgrid(np.arange(14),ts,np.arange(1,25),indexing='ij')); m=memoria(P,tb,c,t,h); X=np.concatenate([linhas(P,c,t,h,m['raft5']),m['prod'][:,None],m['raft1'][:,None]],1); L.append(X.reshape(14,len(ts),-1)[:4])
    if 'viz' in quais: L.append(vizinhos(d,P,delta)[:,ts].reshape(4,len(ts),-1))
    Z=np.concatenate(L,-1); o=np.full((4,n,1,Z.shape[-1]),np.nan,np.float32); s=ts+24<n; o[:,ts[s]+24,0]=Z[:,s]; return o
for dl in(0,1): print('delta',dl,'causal',A.testa_causal(lambda d:f(d,dl),S,t0=t0),f'{time.time()-ti:.0f}s',flush=True)
# positive controls: each block with a deliberate leak must be caught by the harness message 'LEAK'
def vaza_viz(d):
    P=prepara(d,0); ts=np.arange(t0-40,t0+30); Z=vizinhos(d,P,0)[:,ts+1].reshape(4,len(ts),-1); o=np.full((4,P['n'],1,Z.shape[-1]),np.nan,np.float32); o[:,ts+24,0]=Z; return o
def vaza_alvo(d):  # target-level block taken one hour too far (forecast not issued yet)
    P=prepara(d,0); ts=np.arange(t0-40,t0+30); o=np.full((4,P['n'],1,P['G'].shape[-1]),np.nan,np.float32); o[:,ts+24,0]=P['G'][:4][:,ts+25]; return o
for nome,g in(('proprias, observacao de t+1',lambda d:f(d,-1,('prop',))),('vizinhos, observacao de t+1',vaza_viz),('previsao de t+25',vaza_alvo)):
    try: A.testa_causal(g,S,t0=t0); print('FALHOU: vazamento nao detectado em',nome)
    except AssertionError as x: print('controle positivo',nome,'->',x); assert 'LEAK' in str(x)
# delta=1 must not use the observation of hour t itself
E={k:v.copy() for k,v in S.items()}
for k in E:
    if k=='obs' or k.startswith('OBS'): E[k][:,t0:]=rng.normal(50,30,E[k][:,t0:].shape)
a,b=f(S,1)[:,:t0+25],f(E,1)[:,:t0+25]; print('delta 1 ignora a hora t:',bool(((a==b)|(np.isnan(a)&np.isnan(b))).all())); a,b=f(S,0)[:,:t0+25],f(E,0)[:,:t0+25]; print('delta 0 usa a hora t:',not bool(((a==b)|(np.isnan(a)&np.isnan(b))).all()))
Z=vizinhos(S,prepara(S,0),0); print('preenchimento das variaveis de vizinhos por cidade (%)'); [print(A.CID[c],{k:round(100*float(np.isfinite(Z[c,800:-24,:,i]).mean())) for i,k in enumerate(NVIZ)}) for c in range(4)]
