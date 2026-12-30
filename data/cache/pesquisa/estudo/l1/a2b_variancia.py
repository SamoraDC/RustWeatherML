"""How much can less label noise help? v3 features, trees trained on disjoint halves of the weeks (even / odd), 3 seeds each. Difference of the two halves = 2 x sampling variance at n/2."""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/l1')
from comum import *
X,N,b,y=tabela('v3'); al=y-b; h=np.broadcast_to(np.arange(X.shape[1])[None,:,None],al.shape)
for s in map(int,sys.argv[1].split(',')):
    for q in(0,1):
        f=f'{AQ}/arr/metade{q}_v3_s{s}.npy'
        if os.path.exists(f): continue
        t=time.time(); P=anda(X,np.where((h//168)%2==q,al,np.nan),dict(seed=s),treinador=treina_gpu)+b; np.save(f,P.astype(np.float32)); print('half',q,s,'MAE',np.nanmean(np.abs(y-P),(0,1)).round(4),f'{time.time()-t:.0f}s',flush=True)
