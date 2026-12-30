"""Leakage lens, 8 (saved forecasts only): (a) C4 split by training freshness: in the first two months of every 4-month block v3 and the new model have the SAME training cut-off, in the last two v3 has two more months; (b) is the gain of C4 at clean hours (00/06/12/18 UTC) really smaller than at the hours interpolated with later runs? paired, week by week; (c) C1 by distance to the nearest training station and by network."""
import sys,os; H='/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo'; os.chdir(H); sys.path[:0]=[H,H+'/s8']; import arnes as A,piscina as Q,dados_ma as D,numpy as np,warnings; from scipy import stats; warnings.simplefilter('ignore'); f3=lambda r:f"{r['ganho']:+.2f}% [{r['ic'][0]:+.2f}; {r['ic'][1]:+.2f}]"
y=np.load('s5/cid_temp.npz')['y'][...,None]; hr=np.arange(y.shape[1]); v3=np.load('base/v3_visto.npy'); raw=np.load('s8/cid_cru_temp_lead_visto_s1.npz')['m']; BL=A.blocos(meses=4); mid=[A.hora(2025,4,1),A.hora(2025,8,1),A.hora(2025,12,1)]; first=np.zeros(len(hr),bool); last=first.copy()
for (a,b),m in zip(BL,mid): first[a:m]=True; last[m:b]=True
def err(P,k): return np.where(k[None,:,None],np.abs(y-P),np.nan)
def two(P,Q_,k): p,q=err(P,k),err(Q_,k); ok=np.isfinite(p)&np.isfinite(q); return np.where(ok,p,np.nan),np.where(ok,q,np.nan)
print('(a)');
for n,P in(('raw seen',raw),('half-half with v3',.5*raw+.5*v3)):
    for g,k in(('same cut-off (first 2 months of each block)',first),('v3 fresher by 2 months',last)): p,q=two(v3,P,k); print(f"v3 -> {n:18} {g:44} all {f3(A.ganho_t(p,q))} | Brazil {f3(A.ganho_t(p,q,cid=range(4)))}")
print('(b)')
def weekly(p,q,cid):
    f=lambda x:A._sem(np.nansum(x,2)); a,b=f(p)[cid],f(q)[cid]; u=a.sum(0)>0; a,b=a[:,u],b[:,u]; R=b.sum(1)/a.sum(1); return (-100*(b-R[:,None]*a)/a.mean(1,keepdims=True)).mean(0),100*(1-R).mean()
te=hr>=A.hora(2025,2,1)
for n,P in(('raw seen',raw),('half-half with v3',.5*raw+.5*v3)):
    for c,cid in(('all',range(14)),('Brazil',range(4))):
        z1,g1=weekly(*two(v3,P,te&(hr%6==0)),list(cid)); z2,g2=weekly(*two(v3,P,te&(hr%6!=0)),list(cid)); dz=z1-z2; se=dz.std(ddof=1)/np.sqrt(len(dz)); t=(g1-g2)/se; print(f"v3 -> {n:18} {c:7} clean {g1:+.2f}% minus other hours {g2:+.2f}% = {g1-g2:+.2f} points, 95 % [{g1-g2-stats.t.ppf(.975,51)*se:+.2f}; {g1-g2+stats.t.ppf(.975,51)*se:+.2f}] p={2*(1-stats.t.cdf(abs(t),51)):.3f}")
print('(c)'); J=Q.info(); U=np.flatnonzero(J['usa']); F,cel=D.folds(U); z=np.load('s8/p_temp_base_s1.npz'); Y,M=z['Y'],z['M']; ey=float(z['ey']); ma_=np.mean([np.load(f's8/p_temp_base_s{q}.npz')['P'][...,0] for q in(1,2,3)],0)*ey; arv=np.mean([np.load(f's8/arvl1_temp_s{q}.npy') for q in(1,2,3)],0); sem=np.load('s8/p_temp_sem_aprendiz_s1.npz')['P'][...,0]*ey; b1=z['P'][...,0]*ey; c=np.load('s8/p_cru_temp_longo_s1.npz'); ec=np.where(c['M'],np.abs(c['Y']-c['P'][...,0]*float(c['ey'])),np.nan); e=lambda p:np.where(M,np.abs(Y-p),np.nan)
dist=np.full(len(U),np.nan)
for tr,te_ in F: dist[te_]=np.array([Q.km(J['lat'][U[i]],J['lon'][U[i]],J['lat'][U[tr]],J['lon'][U[tr]]).min() for i in te_])
br=J['rede'][U]=='inmet'; print('distance of a held-out station to the nearest training station (km), percentiles 0,10,25,50,75,90,100:',np.percentile(dist,[0,10,25,50,75,90,100]).round().astype(int),'| INMET',int(br.sum()),'median',int(np.median(dist[br])),'| airports',int((~br).sum()),'median',int(np.median(dist[~br]))); W=Y.shape[1]//7
G={'150-300 km':dist<300,'300-600 km':(dist>=300)&(dist<600),'600-1200 km':(dist>=600)&(dist<1200),'over 1200 km':dist>=1200,'INMET (Brazil)':br,'airports (world)':~br}
for n,a,b in(('C1 trees L1 -> MA on filter',e(arv),e(ma_)),('   trees L1 -> MA raw 1800',e(arv),ec),('C2 without -> with memory',e(sem),e(b1))):
    for g,k in G.items(): ok=np.isfinite(a)&np.isfinite(b)&k[:,None,None]; w=lambda x:np.where(ok,x,0.)[:,:W*7].reshape(len(x),W,-1).sum(2); r=A.ganho_pool(w(a),w(b),cel); print(f"{n:28} {g:18} {f3(r)} better at {100*r['melhoram']:.0f}% of {r['estacoes']}")
