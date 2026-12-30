import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import torch,ma2 as ma
from torch.profiler import profile,ProfilerActivity
g=torch.device('cuda'); Z=torch.randn(48,358,8,54,device=g); Y=torch.randn(48,358,8,device=g); M=torch.ones_like(Y); m=ma.MA(54).to(g)
def passo(): a,s=m(Z,Y,M); l=ma.crps(a,s,Y).mean(); m.zero_grad(); l.backward()
for _ in range(5): passo()
with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as p:
    for _ in range(5): passo()
    torch.cuda.synchronize()
print('\n'.join(l[:58]+l[-75:] for l in p.key_averages().table(sort_by='self_cuda_time_total',row_limit=14).split('\n')))
