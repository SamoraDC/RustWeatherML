"""Own-station update of the hours +1..+24. usage: propria.py delta arms   (arms: tab,arv,err,perm)
tab = table memories (prod = production fade, raft1 = hour-dependent slope on the newest error, raft5 = hour-dependent ridge on 5 error summaries); arv = pooled trees on top of raft5; err = trees without the other observations (dew, pressure, wind, cloud, rain); perm = these other observations taken from another day of the same month."""
import sys; sys.path[:0]=['/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo','/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/o1']
from comum import *
import time
delta=int(sys.argv[1]); bra=sys.argv[2].split(','); sem=[int(x) for x in(sys.argv[3] if len(sys.argv)>3 else '1,2,3').split(',')]; D=dados(); P=prepara(D,delta); N=nomes(P); Xp=A.permuta_dias(P['X'],7) if 'perm' in bra else None; iX=[i for i,k in enumerate(N) if k in P['nX']]; fica=[i for i in range(len(N)) if i not in iX]; print(len(N),N,flush=True)
S={k:arr() for k in(['prod','raft1','raft5'] if 'tab' in bra else [])+[f'{b}_s{s}' for b in bra if b!='tab' for s in sem]}; ti=time.time(); imp=np.zeros(len(N))
for ib,(a,b) in enumerate(BL):
    lim=a-A.EMBARGO; tb=tabelas(P,lim); np.savez(f'{AQ}/tab_d{delta}_b{ib}.npz',**tb); cg,tg,hg=grade(P,a,b); mg=memoria(P,tb,cg,tg,hg)
    for k in('prod','raft1','raft5'):
        if k in S: S[k][cg,tg-T0,hg-1]=mg[k]
    if set(bra)=={'tab'}: continue
    Xg={'n':linhas(P,cg,tg,hg,mg['raft5'])}; 
    if 'perm' in bra: Xg['p']=linhas(P,cg,tg,hg,mg['raft5'],Xp)
    for br in bra:
        if br=='tab': continue
        lote=[]; G=Xg['p' if br=='perm' else 'n']; G=G[:,fica] if br=='err' else G
        for s in sem:
            c,t,h=sorteia(P,lim,.12,s*100+ib); m=memoria(P,tb,c,t,h)['raft5']; y=P['e'][c,t+h]-m; Z=linhas(P,c,t,h,m,Xp if br=='perm' else None); lote.append((Z[:,fica] if br=='err' else Z,y,s))
        for s,g in zip(sem,treina_lote(lote)):
            S[f'{br}_s{s}'][cg,tg-T0,hg-1]=mg['raft5']+g.predict(G,num_threads=A.GBDT['num_threads']).astype(np.float32)
            if br=='arv': imp+=g.feature_importance('gain')
    print('bloco',ib,len(y),f'{time.time()-ti:.0f}s',flush=True)
    for k,x in S.items(): np.save(f'{AQ}/p_{k}_d{delta}.npy',x)
for k,x in S.items(): np.save(f'{AQ}/p_{k}_d{delta}.npy',x)
if imp.sum(): i=np.argsort(-imp)[:25]; print('ganho das variaveis (%)',{N[q]:round(100*imp[q]/imp.sum(),1) for q in i})
print('fim',f'{time.time()-ti:.0f}s')
