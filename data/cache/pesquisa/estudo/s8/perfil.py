import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import torch,time
g=torch.device('cuda'); B,D,p=48,358,32; n=B*D
def mede(nome,f,k=8):
    f(); torch.cuda.synchronize(); t=time.time(); [f() for _ in range(k)]; torch.cuda.synchronize(); print(f'{nome:44s}{1000*(time.time()-t)/k:7.2f} ms',flush=True)
X=torch.randn(n,40,p,device=g); A=X.transpose(-1,-2)@X+torch.eye(p,device=g); R=torch.randn(n,p,9,device=g); L=torch.linalg.cholesky(A); q=p*(p+1)//2; G=torch.randn(B,D,q,device=g); Ga=torch.randn(D,D,device=g).tril(); ph=torch.randn(B,D,8,p,device=g); W1=torch.randn(54,64,device=g); Z=torch.randn(B,D,8,54,device=g)
mede('cholesky, 17184 systems of 32',lambda:torch.linalg.cholesky(A)); mede('cholesky_ex (no error check)',lambda:torch.linalg.cholesky_ex(A,check_errors=False)); mede('cholesky_solve, 9 right-hand sides',lambda:torch.cholesky_solve(R,L)); mede('two triangular solves',lambda:torch.linalg.solve_triangular(L.mT,torch.linalg.solve_triangular(L,R,upper=False),upper=True)); mede('inverse by LU (torch.linalg.inv)',lambda:torch.linalg.inv(A)); mede('decayed sums, matrix product',lambda:Ga@G); mede('daily normal equations',lambda:ph.transpose(-1,-2)@ph); mede('one network layer',lambda:Z@W1)
def chol_vet(A):  # column-by-column Cholesky, all systems at once
    L=torch.zeros_like(A)
    for j in range(p):
        v=A[:,j:,j]-(L[:,j:,:j]@L[:,j,:j,None])[...,0]; L[:,j:,j]=v/torch.sqrt(v[:,:1])
    return L
mede('cholesky written column by column',lambda:chol_vet(A)); print('max diff',(chol_vet(A)-L).abs().max().item())
def newton(A,R,k=12):  # conjugate gradients with diagonal preconditioner
    d=1/torch.diagonal(A,dim1=-2,dim2=-1)[...,None]; x=d*R; r=R-A@x; z=d*r; s=z; rz=(r*z).sum(-2,keepdim=True)
    for _ in range(k): As=A@s; a=rz/(s*As).sum(-2,keepdim=True).clamp(min=1e-12); x=x+a*s; r=r-a*As; z=d*r; rn=(r*z).sum(-2,keepdim=True); s=z+rn/rz.clamp(min=1e-12)*s; rz=rn
    return x
mede('conjugate gradient, 12 rounds',lambda:newton(A,R))
