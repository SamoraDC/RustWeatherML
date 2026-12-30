import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/p1')
from comum import *
np.set_printoptions(linewidth=230,precision=2,suppress=True)
F,o=tudo(); d=limpa(F[:,:,:-1]-F[:,:,1:]); e=limpa(F-o[:,:,None,None]); v=limpa(F-F[:,:,:1])
np.save(P1+'/_d.npy',d); np.save(P1+'/_e.npy',e); np.save(P1+'/_v.npy',v)
print('mean-square run-to-run difference D(k)=<(F_k-F_{k+1})^2> after slow bias, C2; rows=models')
for c in range(14):
    x=np.nanmean(d[c]**2,0).T; print(A.CID[c],'nest:',[CURTO[m] for m in range(7) if NINHO[c,m]]); 
    print('\n'.join('   '+CURTO[m].ljust(7)+' D '+' '.join(f'{q:6.2f}' for q in x[m])+'   | MSE obs '+' '.join(f'{q:6.2f}' for q in np.nanmean(e[c,:,:,m]**2,0))+'   | vs F0 '+' '.join(f'{q:6.2f}' for q in np.nanmean(v[c,:,1:,m]**2,0)) for m in range(7)))
