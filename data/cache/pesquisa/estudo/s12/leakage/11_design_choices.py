"""Leakage lens, 11 (saved forecasts only): how much optimism do design choices made on year 2 of the pool carry? Every saved variant of the network on the filter (seed 1) is scored in the first and in the second half of year 2; the winner of one half is judged on the other half. The adopted change (1800 steps) is also checked half by half, for the raw version too."""
import sys,os; H='/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo'; os.chdir(H); sys.path[:0]=[H]; import arnes as A,numpy as np
z=np.load('s8/p_temp_base_s1.npz'); Y,M,cel,ey=z['Y'],z['M'],z['cel'],float(z['ey']); nd=Y.shape[1]; V={'base (600 steps)':z['P'][...,0]*ey}
for n in('longo',): V['longo (1800 steps)']=np.load(f's8/p_temp_{n}_s1.npz')['P'][...,0]*ey
for n in('sum','rates','mae'): V[n]=np.load(f's11/pool_temp_{n}_s1.npz')['P'][...,0]*ey
q=np.load('s8/abl_temp_meia_s1.npz'); V.update({k:q[k][...,0]*ey for k in q.files}); 
for n in('linear','grande','duas'): V[n]=np.load(f's8/abl_temp_{n}_s1.npz')[n][...,0]*ey
arv=np.load('s8/arvl1_temp_s1.npy'); half=[slice(0,182),slice(182,364)]
def g(a,b,s,m=M,y=Y,c=cel): ea,eb=np.abs(y-a)[:,s],np.abs(y-b)[:,s]; ok=m[:,s]&np.isfinite(ea)&np.isfinite(eb); W=ea.shape[1]//7; w=lambda e:np.where(ok,e,0.)[:,:W*7].reshape(len(e),W,-1).sum(2); return A.ganho_pool(w(ea),w(eb),c)
f3=lambda r:f"{r['ganho']:+.2f}% [{r['ic'][0]:+.2f}; {r['ic'][1]:+.2f}]"; G={}
for n,p in V.items(): G[n]=[g(arv,p,s) for s in half]; print(f'trees L1 (seed 1) -> {n:20} Feb-Jul 2025 {f3(G[n][0])} | Aug 2025-Jan 2026 {f3(G[n][1])}')
for i in(0,1): b=max(G,key=lambda n:G[n][i]['ganho']); o=max(G,key=lambda n:G[n][1-i]['ganho']); print(f'best of {len(G)} variants on half {i+1}: {b} {G[b][i]["ganho"]:+.2f}%; the same variant on the other half {G[b][1-i]["ganho"]:+.2f}%, best there is {o} {G[o][1-i]["ganho"]:+.2f}%')
print('1800 against 600 steps, filter version:',[f3(g(V['base (600 steps)'],V['longo (1800 steps)'],s)) for s in half])
c1,c2=(np.load(f's8/p_cru_temp_{n}_s1.npz') for n in('base','longo')); e=float(c1['ey']); print('1800 against 600 steps, raw version   :',[f3(g(c1['P'][...,0]*e,c2['P'][...,0]*e,s,c1['M'],c1['Y'],c1['cel'])) for s in half])
