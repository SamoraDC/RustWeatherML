"""Auditor: size of the error of the at-issue reading in an ordinary (not worst) case. Every day brings one independent piece of news that changes the scores of all forecasts already issued.
Expected advantage at issue = 0 for every forecast. Approximation for many small gains: exp(-2 * 6 * 0.386 / k), k = variance inflation of the sum by the overlap of the leads."""
import numpy as np
P2=0.1931471808; rng=np.random.default_rng(5)
for sd in (.15,.3):
    for name,w in (('one lead, news of the day only',(1,)),('lead 3 only: news of 3 days',(1,1,1)),('leads 1-3 pooled: 3,2,1',(3,2,1)),('leads 1-3, each issued one day earlier: 3,3,2,1',(3,3,2,1))):
        w=np.array(w,float); w/=np.sqrt((w*w).sum()); k=w.sum()**2; n=8000; T=int(2500*(.3/sd)**2/2); hit=0
        for _ in range(3):
            e=rng.standard_normal((n,T+len(w)-1)).astype(np.float32)*sd; X=sum(w[j]*e[:,len(w)-1-j:T+len(w)-1-j] for j in range(len(w))); X=np.clip(X,-1,1); hit+=(np.cumsum(X,1)-2*(3+P2*np.cumsum(X*X,1))>=0).any(1).sum()
        p=hit/(3*n); print(f'daily gain sd {sd}: {name:48} k={k:.2f}: false guarantee {100*p:5.2f} % (approximation {100*np.exp(-24*P2/k):5.2f} %)')
