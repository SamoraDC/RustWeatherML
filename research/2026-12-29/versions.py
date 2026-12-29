"""Build the archived estimator and the distribution kit separately.
Check identities, compare tracked source paths and repeat a wholly synthetic run.
This command never invokes a weather forecast program or reads field data.
"""
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import hashlib
import json
import subprocess
import sys
import tarfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from verify import ROOT,RUN,check,digest,frozen_files,readlist

HIST="exploration-51-before-data"
MARKS={
    HIST:"cbe0c070667605b850cc6294df8557129e23fddeacf16afa8e85f8d584715fae",
    "suite-060":"f654c72ea0e8148f35c2ea764f91c83201c2cced5d10b4fb113958e24bcad9c7",
}
BUNDLE=ROOT/"data/cache/packages/probability-flux-0.6.0.tar.gz"
KIT="49a4ccba1e81c623cfcca55854897bf462e730ddf136f4c4d277862646aab5ff"
TEST=RUN/"h51-demo"
FOLDER="crates/probability-flux/"
SRC_DIRS=("src/","examples/","crates/")
def identities(backup):
    out={}
    for k,h in MARKS.items():
        p=RUN/(k+"-freeze.sha256")
        check(digest(p)==h,"unrecognized manifest")
        frozen_files(backup,p)
        out[k]=readlist(p)
    check(digest(BUNDLE)==KIT,"unrecognized package")
    # The historical report, not a file name alone, identifies each
    # simulated model, forecast and pair of observed score arrays.
    def report(name):
        f=TEST/("audit-"+name+".json")
        check(out[HIST][str(f.relative_to(ROOT))]==digest(f),"changed audit report")
        return json.loads(f.read_bytes())
    for k,m in report("fit")["models"].items():
        check(k in ("full","magnitude","static","residual","old"),"unexpected arm")
        check(digest(TEST/(k+".flux"))==m["sha256"],"altered weight file")
    for lag,(forecast,score) in enumerate(zip(report("forecast"),report("verify"),strict=True)):
        check(forecast["forecast_sha256"]==score["forecast_sha256"]==digest(TEST/f"forecast{lag}.bin"),
              "changed forecast file")
        check(score["scores_sha256"]==digest(TEST/f"scores{lag}.bin"),"changed losses")
    return out

def paths(marks):
    def select(d):
        return {k:v for k,v in d.items() if k.startswith(SRC_DIRS) and k.endswith(".rs")}
    a,b=map(select,[marks[HIST],marks["suite-060"]])
    for name,value in b.items():
        check(digest(ROOT/name)==value,"working version changed relative to test suite "+name)
    paths={t:[] for t in ("identical","modified","first_only","second_only")}
    for k in sorted(set(a)|set(b)):
        key="second_only" if k not in a else "first_only" if k not in b else (
            "identical" if a[k]==b[k] else "modified")
        paths[key].append(k)
    return paths

def run_edition(archive,prefix,folder,declared):
    folder.mkdir()
    sources=[]
    with tarfile.open(archive) as arc:
        for item in arc:
            if not item.name.startswith(prefix):continue
            name=item.name.removeprefix(prefix)
            if not (name=="README.md" or name.startswith("src/") and name.endswith(".rs")):continue
            rel=PurePosixPath(name)
            check(item.isfile() and not rel.is_absolute() and ".." not in rel.parts and
                  name not in sources and item.size<1_000_000,"untrusted source path")
            body=arc.extractfile(item).read()
            if name.endswith(".rs"):
                check(hashlib.sha256(body).hexdigest()==declared[FOLDER+name],"changed source in package "+name)
            dest=folder/rel
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(body)
            sources.append(name)
    expected=set(k.removeprefix(FOLDER) for k in declared if k.startswith(FOLDER+"src/") and k.endswith(".rs"))
    check(expected==set(sources)-{"README.md"},"incomplete code distribution")
    base=["rustc","--edition=2021","-C","codegen-units=1","-C","opt-level=2","--cfg",'feature="research"']
    lib=folder/"libprobability_flux.rlib"
    client=folder/"proof_client"
    subprocess.run(base+["--crate-name","probability_flux","--crate-type=rlib",folder/"src/lib.rs","-o",lib],check=True)
    subprocess.run(base+["--extern",f"probability_flux={lib}",HERE/"versions.rs","-o",client],check=True)
    line=subprocess.check_output([client],text=True,cwd=ROOT)
    numbers={k:float(v) for k,v in (term.split("=") for term in line.strip().split())}
    check(numbers["models"]==5 and numbers["forecasts"]==217728,"wrong comparison size")
    print(folder.name,line.strip(),flush=True)
    return dict(files=len(expected),metrics=numbers)

def main(backup):
    marks=identities(backup)
    result=dict(archived=MARKS,kit=KIT,paths=paths(marks))
    print({k:len(v) for k,v in result["paths"].items()},flush=True)
    with TemporaryDirectory(prefix="editions-",dir=RUN) as temp:
        result["0.1.0"]=run_edition(backup/(HIST+".tar"),FOLDER,Path(temp)/"original",marks[HIST])
        result["0.6.0"]=run_edition(BUNDLE,"probability-flux-0.6.0/",Path(temp)/"release",marks["suite-060"])
    out=RUN/"versions.json"
    text=json.dumps(result,sort_keys=True,allow_nan=False,indent=2)+"\n"
    if out.exists():check(not out.is_symlink() and out.read_text()==text,"different version report")
    else:
        with out.open("x") as stream:stream.write(text)

if __name__=="__main__":
    main(Path(sys.argv[1]))
