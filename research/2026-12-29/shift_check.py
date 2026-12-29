"""Independent sensitivity audit, fixed synthetic law only (51d).
Integrate paired score differences from the minus-infinite limiting value.
The Rust endpoint implementation uses a tent-basis dot product instead.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit

sys.path.insert(0,str(Path(__file__).resolve().parent))
from flux_audit import J, KNOTS, UNIT, WEIGHT, check, filehash, save

def piece(left,right,dleft,dright,portion):
    # Evaluate ∫d on the physical line. The logistic derivative is u(1-u).
    distance = np.atleast_1d(portion)[:,None]*UNIT
    u = left+(right-left)*distance
    correction = dleft[:,None]+distance*(dright-dleft)[:,None]
    # At both tails cancel the appropriate factor exactly, including
    # zero-length quadrature intervals and rounded endpoint values.
    if left==0.:
        integrand = (dright[:,None]/right)/(1-u)
    elif right==1.:
        integrand = (dleft[:,None]/(1-left))/u
    else:
        integrand = correction/(u*(1-u))
    return -2*(right-left)*portion*(integrand @ WEIGHT)

def bounds(d,initial,lo,hi):
    gain=initial.copy()
    mn=np.full(len(d),np.inf)
    mx=-mn
    for j,(l,r) in enumerate(zip(KNOTS[:-1],KNOTS[1:])):
        a,b=d[:,j],d[:,j+1]
        crossing = np.isfinite(a)&(a*b<0)
        extremum = np.divide(a,a-b,out=np.zeros_like(a),where=crossing)
        left=np.clip((lo-l)/(r-l),0.,1.)
        right=np.clip((hi-l)/(r-l),0.,1.)
        valid=(l<=hi)&(lo<=r)
        for u in (left,right,np.clip(extremum,left,right)):
            now=gain+piece(l,r,a,b,u)
            mn=np.where(valid,np.minimum(now,mn),mn)
            mx=np.where(valid,np.maximum(now,mx),mx)
        gain+=piece(l,r,a,b,1.)
    assert np.all(mn<=mx)
    return mn,mx

def integrate(b,lo,hi):
    d=b-KNOTS
    energy=np.zeros(len(d))
    initial=np.zeros(len(d))
    for j,(l,r) in enumerate(zip(KNOTS[:-1],KNOTS[1:])):
        u=l+UNIT*(r-l)
        p=d[:,j,None]*(1-UNIT)+d[:,j+1,None]*UNIT
        w=WEIGHT*(r-l)/(u*(1-u))
        energy+=p**2 @ w
        initial-=((2*(u-1)+p)*p) @ w
    distance=np.max(abs(d),axis=1)
    lower,upper=bounds(d,initial,np.zeros(len(b)),np.ones(len(b)))
    local_l,local_u=bounds(d,initial,expit(lo),expit(hi))
    assert (lower<=local_l+1.e-12).all() and (upper+1.e-12>=local_u).all()
    assert (local_u-local_l <= 2*distance*(hi-lo)+1.e-12).all()
    return np.column_stack([energy,distance,lower,upper,local_l,local_u,-.2*energy,energy-.06*np.sqrt(energy)])

def main(where):
    src=where/"known.csv"
    out=where/"shift.csv"
    orig=np.loadtxt(src,skiprows=1,delimiter=",")
    arr=np.loadtxt(out,skiprows=1,delimiter=",")
    assert filehash(src)=="a3d895d7c05fc115a2d058501a4804a1ecebe40dbc04b93781408fdfd2320cf6"
    assert arr.shape==(9252,35) and np.isfinite(arr).all()
    assert np.array_equal(arr[:,:4],orig[:,:4])
    assert np.array_equal(arr[:,14:],orig[:,12:])
    assert np.array_equal(arr[:,4],(arr[:,3]%41)/5-4)
    assert np.array_equal(arr[:,5],arr[:,4]+(arr[:,3]%7)/4)
    estimates=integrate(arr[:,14:],arr[:,4],arr[:,5])
    error=check(arr[:,6:14],estimates,1e-9)
    results=dict(rows=len(arr),sha256=filehash(out),maximum_error=error,comparisons=int(estimates.size),
                 positive_and_negative=int(((arr[:,8]<0)&(arr[:,9]>0)).sum()),
                 comparison_max_error=np.max(abs(arr[:,6:14]-estimates),axis=0).tolist())
    print(results)
    save(where/"shift.json",results)

if __name__=="__main__":
    assert __debug__
    main(Path(sys.argv[1]) if len(sys.argv)==2 else Path("data/cache/r35/h51-demo"))
