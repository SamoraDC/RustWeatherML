"""Check the actual Rust kernel against Python's erfc, including tail direction."""
from pathlib import Path
import math, struct, sys, json, hashlib

if not __debug__ or sys.argv[1:] not in (["original"], ["repaired"]):
    raise SystemExit("Run with original or repaired and the matching Rust stream.")
mode=sys.argv[1]
root=Path(__file__).resolve().parents[2]
source=root/"src/models/numeric.rs"
raw=sys.stdin.buffer.read()
rows=list(struct.iter_unpack("<ddd",raw))
m=78000
grid=rows[:2*m+1]
assert len(rows)==2*m+1+48
assert all(z==(i-m)/2000. for i,(z,_,_) in enumerate(grid))
bad=sum(int(not (0.<=p<=1.)) for z,d,p in grid)
out_of_range=sum(int(abs(1.-2.*p)>1.) for z,d,p in grid)
descending=sum(int(a[2]>b[2]) for a,b in zip(grid,grid[1:]))
d_sym=max(abs(a[2]+b[2]-1.) for a,b in zip(grid,reversed(grid)))
negative=min(grid,key=lambda r:r[-1])
positive=max(grid,key=lambda r:r[-1])
r = dict(rows=len(grid),special=len(rows)-len(grid),out_of_range=bad,derivative_outside_unit=out_of_range,
         descending=descending,symmetry=d_sym,smallest_p=negative[-1],smallest_at=negative[0],
         largest_p=positive[-1],largest_at=positive[0],source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
         stream_sha256=hashlib.sha256(raw).hexdigest())
abs_cdf=rel_d=rel_tail=abs_derivative=0.
for z,d,p in rows:
    assert math.isfinite(d) and d>=0 and math.isfinite(p)
    ref=.5*math.erfc(-z/math.sqrt(2.))
    abs_cdf=max(abs_cdf,abs(p-ref))
    abs_derivative=max(abs_derivative,abs((1.-2.*p)-(1.-2.*ref)))
    if abs(z)<=37.:
        rel_d=max(rel_d,abs(1.-d/(math.exp(-.5*z*z)/math.sqrt(math.tau))))
    if -37.<=z<=-2.:
        rel_tail=max(rel_tail,abs(1.-p/ref))
r.update(max_error_cdf=abs_cdf,max_error_derivative=abs_derivative,
         max_relative_density=rel_d,max_relative_left_tail=rel_tail)
r["passes"]=(not bad and not out_of_range and not descending and d_sym<=1e-15 and
             abs_cdf<=5e-15 and rel_d<=2e-13 and rel_tail<=5e-13 and
             all(0.<=p<=1. and (z < -37. or p>0.) for z,_,p in rows))
dest=root/("data/cache/r35/normal-"+mode+".json")
text=json.dumps(r,allow_nan=False,sort_keys=True,indent=2)+"\n"
if dest.exists():
    assert not dest.is_symlink() and dest.read_text()==text
else:
    with dest.open("x") as f:
        f.write(text)
print(text)
if mode=="repaired":
    assert r["passes"]
