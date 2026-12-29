"""The training that sleeps gives exactly the same weights as the one that spins (small random data on the card)."""
import sys,importlib.util,torch,time; sys.path.insert(0,'/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/s8'); import ma2
q=importlib.util.spec_from_file_location('antes',sys.argv[1]); antes=importlib.util.module_from_spec(q); q.loader.exec_module(antes); g=torch.Generator().manual_seed(0); Z=torch.randn(20,120,8,12,generator=g).cuda(); Y=torch.randn(20,120,8,generator=g).cuda(); M=(torch.rand(20,120,8,generator=g)<.9).float().cuda(); R=[]
for m in(antes,ma2): torch.cuda.synchronize(); a,b=time.time(),time.process_time(); r=m.treina(Z,Y,M,passos=25,lote=16,sem=1); torch.cuda.synchronize(); print(m.__name__,f'{time.time()-a:.2f}s processador {time.process_time()-b:.2f}s'); R.append(torch.cat([p.detach().flatten() for p in r.parameters()]))
print('maior diferenca entre os pesos',(R[0]-R[1]).abs().max().item()); assert torch.equal(R[0],R[1])
