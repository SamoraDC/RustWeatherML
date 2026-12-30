"""Writes a trained network in the format read by src/models/master.rs. usage as a module: grava(path, model, names, mean, scale, unit)"""
import json,math,torch
def camada(l): return dict(rows=l.weight.shape[0],weights=[round(float(x),8) for x in l.weight.detach().cpu().double().flatten()],bias=[round(float(x),8) for x in l.bias.detach().cpu().double()])
def dicio(m,nomes,me,dp,ey): return dict(inputs=list(nomes),mean=[float(x) for x in me],scale=[float(x) for x in dp],unit=float(ey),kappa=math.exp(m.lka.item()),keep=math.exp(-math.exp(m.ltx.item())),first=camada(m.c1),second=camada(m.c2),out=camada(m.sai),skip=camada(m.lin))
def grava(p,*a): json.dump(dicio(*a),open(p,'w'))
if __name__=='__main__':  # small fixture for the Rust test: forecasts of a random network and its apprentice computed by PyTorch in float64
    import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import ma2 as ma
    torch.manual_seed(5); k,D,H=4,6,3; m=ma.MA(k,H=6,p=2,meia=3.).double().eval()
    with torch.no_grad(): [q.add_(.3*torch.randn_like(q)) for n,q in m.named_parameters() if n not in('ltx','lka')]
    Z=torch.randn(1,D,H,k).double(); Y=torch.randn(1,D,H).double(); M=(torch.rand(1,D,H)<.8).double(); me=[.5,-1.,2.,0.]; dp=[2.,.5,1.,3.]
    with torch.no_grad(): u,s=m(Z,Y,M)
    X=Z[0]*torch.tensor(dp).double()+torch.tensor(me).double(); j=dict(network=dicio(m,['a','b','c','d'],me,dp,1.7),days=[dict(rows=[[round(float(x),8) for x in X[d,h]] for h in range(H)],target=[float(Y[0,d,h])*1.7 if M[0,d,h] else None for h in range(H)],mean=[float(u[0,d,h])*1.7 for h in range(H)],spread=[float(s[0,d,h])*1.7 for h in range(H)]) for d in range(D)]); json.dump(j,open(sys.argv[1],'w')); print('ok',len(json.dumps(j)))
