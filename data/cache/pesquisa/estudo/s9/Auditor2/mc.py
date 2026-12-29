"""Auditor: independent Monte Carlo check of the probabilities of errors.py and errors2.py (different code, seeds fixed), and the case of spells of 4 days (forecasts issued up to 3 days before)."""
import numpy as np
P2=0.1931471808; rng=np.random.default_rng(1)
def paths(N,T,eps=1.,block=1):
    w=rng.random((N,-(-T//block)))<1/(1+eps); return np.repeat(np.where(w,eps,-1.),block,1)[:,:T]
def bound(X): return np.cumsum(X,1)-2*(3+P2*np.cumsum(X*X,1))
def show(n,h): p=h.mean(); print(f'{n:62} {100*p:6.2f} % +- {100*(p*(1-p)/len(h))**.5:.2f}')
N=100000; X=paths(N,365)
show('as proved, fair coin, 365 days',(bound(X)>=0).any(1))
R=np.zeros(N); hit=np.zeros(N,bool)                                                  # best start date: running maximum over all starts
C=np.concatenate([np.zeros((N,1)),np.cumsum(X-2*P2*X*X,1)],1); hit=(C[:,1:]-np.minimum.accumulate(C,1)[:,:-1]>=6).any(1); show('best start date chosen afterwards, fair coin, 365 days',hit)
S=np.cumsum(X,1); V=np.cumsum(X*X,1); h=np.zeros(N,bool)
for l in np.concatenate([np.linspace(.01,.1,19),np.linspace(.12,.98,44)]): h|=(l*S-(-np.log(1-l)-l)*V>=np.log(20)).any(1)
show('best bet chosen afterwards, fair coin, 365 days',h)
for b in (3,4): show(f'spells of {b} days, fair coin, 365 days (advantage at issue = 0)',(bound(paths(N,365,1.,b))>=0).any(1))
for b,T in ((1,2400),(3,1200),(4,1200)): show(f'spells of {b} days, +0.05 almost always, -1 rarely, {T} days',(bound(paths(20000,T,.05,b))>=0).any(1))
print('worst case of the at-issue reading, spells of b days: 20^(-1/b) =',{b:round(100*20**(-1/b),1) for b in (1,2,3,4)},'%')
