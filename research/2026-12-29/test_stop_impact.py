"""Challenge the independent 51x reader using the simulated panel only."""
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from stop_check import EXE, Panel, HOURS, TEST, reference

def check():
    p=Panel("simulated")
    x=p.inputs(HOURS,0)[:,TEST:]
    t=p.targets(HOURS)[:,TEST:]
    original=reference(p,x,t)
    assert original.shape==(2,3024,3,6)
    index=tuple(int(i) for i in np.argwhere(np.isfinite(t))[0])
    where=(*index,1)
    with tempfile.TemporaryDirectory(dir=EXE.parent) as folder:
        path=Path(folder)/"ref.bin"
        def call(case):
            b=subprocess.run([EXE,"simulated",path],capture_output=True,check=False)
            if case=="original":
                assert b.returncode==0 and b.stdout==(EXE.parent/"stopping.txt").read_bytes(),b.stderr
            else:
                assert b.returncode==101 and b"panicked" in b.stderr and b"group " not in b.stdout,case
            print("checked",case)
        original.tofile(path)
        call("original")
        path.write_bytes(original.tobytes()[:-1])
        call("truncated")
        path.write_bytes(original.tobytes()+b"x")
        call("extended")
        for label,column,alternate in (
            ("station",0,1-index[0]),("shift",1,original[(*where,1)]+1),("lead",2,1),
            ("other_reading",3,original[(*where,3)]+.25),("missing_reading",3,np.nan),
            ("infinite_center",4,np.inf),("missing_center",4,np.nan),
            ("zero_scale",5,0.),("negative_scale",5,-1.),("missing_scale",5,np.nan),
        ):
            corrupted=original.copy()
            corrupted[(*where,column)]=alternate
            corrupted.tofile(path)
            call(label)
        original.tofile(path)
        call("original")

if __name__=="__main__":
    if not __debug__:raise RuntimeError("assertions disabled")
    check()
