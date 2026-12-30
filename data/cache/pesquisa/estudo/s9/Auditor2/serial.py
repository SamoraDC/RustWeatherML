"""Auditor: how much does the at-issue problem matter on real daily gains? Exploration period only (the one garantia.py uses). Serial correlation of the daily gains of the four comparisons,
and the certified total with the constant 3 (proved for the eve of the day), 12.3 (information 2 days older) and 17.6 (3 days older). usage: serial.py"""
import sys,os; E='/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/'; os.chdir(E); sys.path.insert(0,E); import numpy as np, arnes as A
P2=.1931471808; a=A.hora(2025,2,1); y=np.load('s5/cid_temp.npz')['y'][...,None]; y=np.broadcast_to(y,(14,y.shape[1],3))[:,a:]
v3=np.load('base/v3_visto.npy')[:,a:]; m=np.mean([np.load(f's8/cid_temp_base_s{s}.npz')['m'] for s in(1,2)],0)[:,a:]; arv=np.load('s4/UP_enc.npy')[:,a:]; fil=np.load('s5/cid_temp.npz')['an'][:,a:]
def daily(p,q,leads,c=.5):
    p,q,o=p[...,leads],q[...,leads],y[...,leads]; ok=np.isfinite(p)&np.isfinite(q)&np.isfinite(o); X=[]
    for d in range(p.shape[1]//24):
        s=slice(24*d,24*d+24); k=ok[:,s]
        if k.any(): X.append(np.mean((abs(p[:,s]-o[:,s])-abs(q[:,s]-o[:,s]))[k])/max(c,np.mean(abs(p[:,s]-q[:,s])[k])))
    return np.array(X)
for n,p,q in(('trees -> new',arv,m),('v3 -> blend',v3,.5*m+.5*v3),('v3 -> new',v3,m),('filter -> new',fil,m)):
    for t,l in(('leads 1-3',[0,1,2]),('lead 1',[0]),('lead 3',[2])):
        x=daily(p,q,l); e=x-x.mean(); r=[(e[j:]*e[:-j]).mean()/(e*e).mean() for j in range(1,6)]; S,V=x.sum(),(x*x).sum(); k=1+2*sum(r[:3])
        print(f'{n:14}{t:10} days {len(x)}; mean {x.mean():+.4f}, sd {x.std():.4f}, max |x| {abs(x).max():.2f}; correlation at 1..5 days '+' '.join(f'{v:+.2f}' for v in r)+f'; inflation {k:.2f}; total {S:+.1f}; certified with 3: {S-2*(3+P2*V):+.1f}, 12.3: {S-2*(12.3+P2*V):+.1f}, 17.6: {S-2*(17.6+P2*V):+.1f}')
