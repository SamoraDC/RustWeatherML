"""Verify both the historical snapshots and the programs that will run.

The tree under development is not expected to match a snapshot. The older
numerical routines linked into an executable are not read at runtime. An
independent digest is required for each current executable and review script.
This program does not unpack archives or interpret forecasts or observations.
It verifies bytes on a fixed allow-list of the isolated open inputs.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from snapshot_inputs import ARCHIVE, TARGETS
from verify import ROOT, RUN, check, digest, frozen_files, readlist

INPUTS_PIN="fc240f024fd73e5f26922bec88ab4ec45da90267aff581a39b72fa453a4430de"
INPUTS=ROOT/"research/snapshot_inputs.json"
PREFIX={f"data/cache/r35/prefix{i}.json" for i in range(1,5)}
PINS={
    "verdict-engine":"b2f3523d775aeb6f369a07d85cdee813e287fdead342993a4b79db56c9183faf",
    "exploration-51-before-data":"cbe0c070667605b850cc6294df8557129e23fddeacf16afa8e85f8d584715fae",
    "envelope-source":"d131ba5134033a654bc1ba7b8e7588c2f1dbb3a344cbdcb2553093f49c82e453",
    "fit-stability-engine":"66c24e70d321051aae2c7663e9ae05a2d3c0862886cdea5dbe04dc8fbee0e79c",
    "threshold-engine":"3b678d5fef7f6bd4db9d3e1ec23e391929017acbe8a960c1be8a7130dd144afd",
    "labels-method":"21789ae78c37c703d1cc73cc840c09c627570d4a6f8343ddfa07f41902cb04c1",
    "parts-method":"3b72b0d5503389e1650f9f59e1365fbf762742a3efd0d7e2e7676f74b3404373",
    "gaps-method":"9c74651d980d368098187ecb204608cd02c64f32629c46145f67cb093fe25629",
}
# Guard added after the historical snapshot. This wrapper rejects development
# builds. Same scientific CLI parameters as the archived RESEARCH_FROZEN=1 path.
WRAPPER="6a62f02c7e470f501f2db2c36ab02b73479b22ca3d4705ba682a61964b5b8e33"
POOL="aba9175a91c4ee5ac4ddfdd29fa2d268b629bf15f11c23ff59376714fe4515db"

def fixed_sources(path,expected=INPUTS_PIN):
    check(path.resolve()==path and digest(path)==expected,"unexpected input manifest")
    doc=json.loads(path.read_bytes())
    check(doc["origin"]==ARCHIVE and set(doc["inputs"])==TARGETS,"changed set of inputs")
    return {"data/cache/"+name:v["sha256"] for name,v in doc["inputs"].items()}

def compare_active(root,files):
    for name,expected in files.items():
        path=root/name
        check(root in path.parents and path.resolve()==path and digest(path)==expected,
              "changed active program or input "+name)

def inspect(archives,check_pool=False):
    snapshots={}
    running={"research/open-trial":WRAPPER}
    for stage,pin in PINS.items():
        path=RUN/(stage+"-freeze.sha256")
        check(digest(path)==pin,"unexpected study manifest for "+stage)
        snapshots[stage]=frozen_files(archives,path)
        for name,expected in readlist(path).items():
            if (name.startswith(("data/cache/r35/frozen-build/","data/cache/r35/extra-build/"))
                or (name.startswith("research/") and name.endswith(".py"))
                or name in PREFIX
                or name in ["data/cache/r35/binaries.sha256","research/cpu",
                            "data/cache/r35/verdict-51/audit","data/cache/r35/verdict-51/weeks.bin"]):
                check(running.setdefault(name,expected)==expected,"inconsistent recorded file "+name)
    needed=["frozen-build/"+s for s in ("train","flux","paired","native_audit","guard_calendar","instrument")]
    needed+=["extra-build/"+s for s in ("decision_profile","fit_stability","flux_envelope","sensor_gaps","distribution_gaps","training_labels","explain_weather")]
    for name in needed:
        check("data/cache/r35/"+name in running,"no attested program "+name)
    check(PREFIX<=running.keys(),"incomplete history of teaching models")
    check({"data/cache/r35/verdict-51/audit","data/cache/r35/verdict-51/weeks.bin"}<=running.keys(),
          "missing aggregation audit")
    if check_pool:
        running.update(fixed_sources(INPUTS))
        running["data/cache/r35/separated-pool.bin"]=POOL
    compare_active(ROOT,running)
    return dict(snapshots=snapshots,active=running,pool_checked=check_pool)

if __name__=="__main__":
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("archive",type=Path,help="directory with the original .tar files")
    cmd.add_argument("--pool",action="store_true",help="also verify the separated teaching set")
    cmd.add_argument("--write",type=Path,help="create a new record of this check")
    args=cmd.parse_args()
    result=inspect(args.archive,args.pool)
    if args.write:
        with args.write.open("x") as f:
            json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
            f.write("\n")
    print(len(result["snapshots"]),"snapshots,",
          sum(x["verified"] for x in result["snapshots"].values()),"archived entries,",
          len(result["active"]),"active files, separated pool verified:",args.pool)
