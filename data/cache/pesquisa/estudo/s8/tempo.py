import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import torch,ma,ma2,time
g=torch.device('cuda'); Z=torch.randn(48,358,8,54,device=g); Y=torch.randn(48,358,8,device=g); M=torch.ones_like(Y)
for nome,mod in(('automatic',ma),('by hand',ma2)):
    m=mod.MA(54).to(g); 
    for r in range(2):
        torch.cuda.synchronize(); t=time.time()
        for _ in range(15): a,s=m(Z,Y,M); l=mod.crps(a,s,Y).mean(); m.zero_grad(); l.backward()
        torch.cuda.synchronize(); dt=(time.time()-t)/15
    print(f'{nome}: {1000*dt:.1f} ms per step, peak memory {torch.cuda.max_memory_allocated()/1e9:.2f} GB'); torch.cuda.reset_peak_memory_stats()
