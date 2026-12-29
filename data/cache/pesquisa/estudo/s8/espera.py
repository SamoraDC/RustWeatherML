"""While the card works the program sleeps instead of spinning: same results, far less processor heat."""
import torch
class Espera:
    """call once per training step; at most one step stays queued behind the current one"""
    def __init__(s,dev): s.e=[torch.cuda.Event(blocking=True) for _ in range(2)] if torch.device(dev).type=='cuda' else None; s.i=0
    def __call__(s):
        if s.e is None: return
        s.e[s.i%2].record(); s.i+=1
        if s.i>1: s.e[s.i%2].synchronize()
if __name__=='__main__':
    import time
    def roda(esp):
        torch.manual_seed(0); x=torch.randn(1500,1500,device='cuda'); e=Espera('cuda'); torch.cuda.synchronize(); a,b=time.time(),time.process_time()
        for _ in range(120):
            for _ in range(8): x=torch.tanh(x@x/40)
            if esp: e()
        r=x.sum().item(); return r,time.time()-a,time.process_time()-b
    for esp in(False,True): r,t,c=roda(esp); print('dormindo' if esp else 'girando ',f'resultado {r:.6f} tempo {t:.2f}s processador {c:.2f}s ({100*c/t:.0f} %)')
