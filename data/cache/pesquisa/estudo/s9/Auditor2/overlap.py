"""Auditor: only forecasts are compared here, never the observations (no score is computed). How often is the mean disagreement of a day above c = 0.5 C in the comparisons of s8/garantia.py?"""
import sys,os; E='/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/'; os.chdir(E); sys.path.insert(0,E); import numpy as np, arnes as A
a=A.hora(2025,2,1); ok0=np.isfinite(np.load('s5/cid_temp.npz')['y'][:,a:])[...,None]
v3=np.load('base/v3_visto.npy')[:,a:]; m=np.mean([np.load(f's8/cid_temp_base_s{s}.npz')['m'] for s in(1,2)],0)[:,a:]; arv=np.load('s4/UP_enc.npy')[:,a:]; fil=np.load('s5/cid_temp.npz')['an'][:,a:]
for n,p,q in(('trees -> new',arv,m),('v3 -> blend',v3,.5*m+.5*v3),('v3 -> new',v3,m),('filter -> new',fil,m)):
    ok=np.isfinite(p)&np.isfinite(q); D=p.shape[1]//24; d=np.abs(p-q); f=lambda k:np.array([d[:,24*i:24*i+24][k[:,24*i:24*i+24]].mean() if k[:,24*i:24*i+24].any() else 0 for i in range(D)])
    x=f(ok&ok0); y=f(ok); r=np.array([(ok&ok0)[:,24*i:24*i+24].sum()/max(1,ok[:,24*i:24*i+24].sum()) for i in range(D)])
    print(f'{n:14} days {D}; daily mean disagreement: median {np.median(x):.3f} C, 95 % {np.quantile(x,.95):.3f}, max {x.max():.3f}; days above 0.5 C: {(x>.5).sum()}; share of planned cases with a reading: median {np.median(r):.3f}, min {r.min():.3f}; largest change of the disagreement caused by missing readings {np.abs(x-y).max():.4f} C')
