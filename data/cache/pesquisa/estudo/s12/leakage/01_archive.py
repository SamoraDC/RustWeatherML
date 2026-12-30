"""Leakage lens, 1: what is really inside the fixed-lead archive (14 cities, explore tier only)?
(a) at which UTC hours does the archived series switch from one model run to the next (roughness of the hourly series);
(b) how were the hours between native 3/6-hourly steps filled: linear or 4-point (Hermite / Catmull-Rom)? i.e. which LATER native steps enter hour h;
(c) are lead l and lead l+1 (or the 0-6 h series) ever copies of each other;
(d) error growth with lead, model by model."""
import os,sys,numpy as np,warnings; warnings.simplefilter('ignore')
R='/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/dados/'; T=np.load(R+'explora_ms/T.npy',mmap_mode='r'); TL=np.load(R+'explora_ms/TL.npy',mmap_mode='r'); Z=np.load(R+'explora/Z_T.npy',mmap_mode='r')[:14]; o=np.load(R+'explora_ms/obs.npy',mmap_mode='r')[...,0]
M=['ifs025','gfs','icon','gem','jma','arpege','aifs']; n=T.shape[1]; h=np.arange(n); print('T',T.shape,'TL',TL.shape,'Z',Z.shape)
print('\n(a) mean |second difference| by hour of the day mod 6 (C); a run switch or a native knot shows as a peak')
for m in range(7):
    for l in(0,1,2):
        x=np.array(T[:,:,l,m]); d=np.abs(x[:,2:]-2*x[:,1:-1]+x[:,:-2]); c=(h[1:-1])%6; print(f'{M[m]:7} lead {l+1}',[round(float(np.nanmean(d[:,c==k])),3) for k in range(6)])
print('\n(b) share of the hours between native steps reproduced within 0.11 C by each rule, native steps p hours apart (year 2)')
def cr(a,b,pr,nx,x): return a+x*(b-pr)/2+x*x*(pr-2.5*a+2*b-nx/2)+x**3*(1.5*a-1.5*b+(nx-pr)/2)
for m,p in((0,3),(3,3),(4,6),(6,6),(5,3),(1,3)):
    for l in(0,2):
        x=np.array(T[:,8784:,l,m],np.float64); k=x.shape[1]//p; y=x[:,:k*p:p]; r={}
        for j in range(1,p):
            a,b,pr,nx=y[:,1:-2],y[:,2:-1],y[:,:-3],y[:,3:]; v=x[:,p+j:p+j+p*a.shape[1]:p][:,:a.shape[1]]; f=j/p; lin=a+f*(b-a); q=np.isfinite(v)&np.isfinite(a)&np.isfinite(b)&np.isfinite(pr)&np.isfinite(nx); r[j]=(round(float((np.abs(v-lin)[q]<.11).mean()),3),round(float((np.abs(v-cr(a,b,pr,nx,f))[q]<.11).mean()),3))
        print(f'{M[m]:7} lead {l+1} step {p} h: hour offset -> (linear, 4-point)',r)
print('\n(c) share of identical values: lead1=0-6h series, lead2=lead1, lead3=lead2, lead4=lead3 (year 1 | year 2)')
for m in range(7):
    s=[]
    for a,b in((0,8784),(8784,n)):
        L=[np.array(Z[:,a:b,m])]+[np.array(T[:,a:b,l,m]) for l in range(3)]+[np.array(TL[:,a:b,0,m])]; s.append([round(float((np.abs(L[i+1]-L[i])<.005)[np.isfinite(L[i+1])&np.isfinite(L[i])].mean()),3) if (np.isfinite(L[i+1])&np.isfinite(L[i])).any() else None for i in range(4)])
    print(f'{M[m]:7}',s)
print('\n(d) MAE by lead (0-6 h, 1, 2, 3, 4), mean over the cities, year 2; and share of missing hours')
for m in range(7):
    L=[np.array(Z[:,8784:,m])]+[np.array(T[:,8784:,l,m]) for l in range(3)]+[np.array(TL[:,8784:,0,m])]; print(f'{M[m]:7}',[round(float(np.nanmean(np.abs(x-o[:,8784:]))),3) for x in L],[round(float(np.isnan(x).mean()),3) for x in L])
