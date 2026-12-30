"""Prepare only the fixed 232-day H51 design before H48 finishes.
The second operation checks equality and only reads the main trial directory.
"""
import json
from pathlib import Path
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"research"))
from verify import RUN,readlist,digest,check
from verify_trial import fixed_sources,INPUTS,PREFIX
R48=RUN.parent/"r48"
W=R48/"h51"
STAGE=R48/"isolated-fit"
EXE=RUN/"frozen-build/flux"
FILE=Path("data/cache/r48/trial/early.json")
def join(tag):
    known=readlist(RUN/(tag+"-freeze.sha256"))
    files=sorted(k for k in known if "/2025-02-01-" in k and k.endswith(".json"))
    check(len(files)==3 and all(f"2025-02-01-{i}-" in f for i,f in enumerate(files,1)),"seed order")
    for f in files:check(digest(ROOT/f)==known[f],"changed early network")
    return b"["+b",".join((ROOT/f).read_bytes() for f in files)+b"]"
def stage():
    check(not STAGE.exists() and not W.exists(),"existing area")
    old=RUN/"trial/early.json"
    check(digest(old)=="908f18d3c13ec4e1c5e69dc78223838874135786d10e02026d01656b46217edf" and
          old.read_bytes()==join("net-6"),"serialization mismatch in replication")
    STAGE.mkdir(mode=0o700)
    def copy(name,hash):
        origin=ROOT/name
        path=STAGE/name
        check(origin.resolve()==origin and path.resolve()==path and STAGE in path.parents,"not isolated")
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(origin,path)
        check(digest(path)==hash,"changed input "+name)
        path.chmod(0o400)
    for name,hash in fixed_sources(INPUTS).items():
        if "/explora_ms/" in name:copy(name,hash)
    known=readlist(RUN/"exploration-51-before-data-freeze.sha256")
    for name in sorted(PREFIX):copy(name,known[name])
    early=STAGE/FILE
    early.parent.mkdir(parents=True)
    early.write_bytes(join("net-r48"))
    early.chmod(0o400)
    check(digest(EXE)==known[str(EXE.relative_to(ROOT))],"wrong executable")
    subprocess.run([EXE,"separated","prepare"],cwd=STAGE,check=True)
    prepared=STAGE/"data/cache/r48/h51"
    check(sorted(p.name for p in prepared.iterdir())==["input-5568-0.bin","thermometer-5568.bin"],
          "unexpected outputs")
    W.mkdir(mode=0o700)
    out={"early":digest(early)}
    for src in prepared.iterdir():
        dst=W/src.name
        shutil.copyfile(src,dst)
        check(digest(src)==digest(dst),"unfinished transfer")
        out[src.name]=digest(src)
        src.chmod(0o400)
    with (R48/"early-design.json").open("x") as f:json.dump(out,f,sort_keys=True,indent=2)
    print(out)
def confirm():
    saved=json.loads((R48/"early-design.json").read_text())
    check((ROOT/FILE).resolve()==ROOT/FILE and digest(ROOT/FILE)==digest(STAGE/FILE)==saved["early"],
          "early networks differ between preliminary and final trial")
    # Uses the actual trial/early.json and write-once equality for both files.
    subprocess.run([EXE,"separated","prepare"],cwd=ROOT,check=True)
    for name in ("input-5568-0.bin","thermometer-5568.bin"):
        check(digest(W/name)==digest(STAGE/"data/cache/r48/h51"/name)==saved[name],"design differs")
    print("identical early teachers, training matrix and training thermometer")
if __name__=="__main__":
    check(len(sys.argv)==2 and ROOT==Path.cwd(),"from repository root")
    {"stage":stage,"confirm":confirm}[sys.argv[1]]()
