"""Closed-form synthetic checks for the two formerly uncontrolled updates."""
import math
import struct

def f32(x): return struct.unpack("f",struct.pack("f",x))[0]
def prob(x): return 1/(1+math.exp(-x))
def logistic(x): return max(0.,x)+math.log1p(math.exp(-abs(x)))

n=10000
odds=math.log(1/(n-1))
b=f32(odds)
p=prob(b)
g=1-2*p
q=2*p*(1-p)
v=f32(f32(.05)*(g/q))
v0=f32(-f32(.05)/(1-p))
def loss(update,background):
    return logistic(-b-update)+logistic(b+update)+(n-2)*logistic(b+background)
print("initial",loss(0,0),"step",v,"new",loss(v,v0),"margin",g*v-2*v**2/8)
# The original check incorrectly applied the guard only to the pair.
# Apply the predeclared formula on the other leaf as well.
print("guarded_pair_only",loss(f32(4*g/2),v0))
safe0=f32(-4*p)
guarded=loss(f32(4*g/2),safe0)
print("guarded_both",guarded,"final_f32",loss(f32(b+f32(4*g/2))-b,f32(b+safe0)-b))
assert (n-2)*v0*v0>8*(-(n-2)*p)*v0
assert loss(v,v0)>loss(0,0)>guarded>loss(f32(4*g/2),v0)
s=0.
for _ in range(25):
    z=prob(odds+s)
    s+=(50-100*z-s)/(1+100*z*(1-z))
print("Newton",s,"derivative",50-100*prob(odds+s)-s)
assert abs(50-100*prob(odds+s)-s)>1.e-8
