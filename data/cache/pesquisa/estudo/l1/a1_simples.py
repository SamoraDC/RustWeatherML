"""Simple set-ups, each defined once. usage: a1_simples.py job [job...]; job = arm:features:seed
seed   = plain base recipe with another seed (bagging)      lr025 = learning rate 0.025, 1000 trees
mono   = prediction must not fall when any recent-error feature rises (basic method)
rec6/rec12 = weight 0.5^(age/half-life) with 6 / 12 months   recP = control: the rec6 weights of shuffled days
l1     = absolute loss instead of squared loss"""
import sys; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/l1')
from comum import *
def meia(d): return lambda h,a:.5**((a-h)/(24.*d))
def embaralha(d):
    def f(h,a):
        w=.5**((a-h)/(24.*d)); nd=a//24+1; p=np.random.default_rng(0).permutation(nd); dia=np.minimum(h//24,nd-1); return .5**((a-24.*p[dia])/(24.*d))
    return f
GPU=os.environ.get('MOTOR')=='gpu'; PX='x' if GPU else ''  # MOTOR=gpu: XGBoost twin of the same recipe, files x<arm>_...
for job in sys.argv[1:]:
    br,v,s=job.split(':'); f=f'{AQ}/arr/{PX}{br}_{v}_s{s}.npy'
    if os.path.exists(f): print('exists',job); continue
    X,N,b,y=tabela(v); par=dict(seed=int(s)); arv=500; peso=None; t=time.time()
    if br=='lr025': par.update(learning_rate=.025); arv=1000
    elif br=='mono': par.update(monotone_constraints=[int(n.startswith(('bias','mem_','err_day'))) for n in N],monotone_constraints_method='basic')
    elif br=='rec6': peso=meia(182.5)
    elif br=='rec12': peso=meia(365.)
    elif br=='recP': peso=embaralha(182.5)
    elif br=='l1': par.update(objective='regression_l1')
    else: assert br=='seed'
    P=anda(X,y-b,par,arv,peso,treinador=treina_gpu if GPU else None)+b; np.save(f,P.astype(np.float32)); print(job,'MAE',np.nanmean(np.abs(y-P),(0,1)).round(4),f'{time.time()-t:.0f}s',flush=True)
