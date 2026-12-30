"""Check the open study's append-only records and optional pre-data snapshots.
Read only named files, never unpack archives and never enter another data split.
Run from the repository root. Python 3.11+, standard library only.
"""
from pathlib import Path, PurePosixPath
import argparse
from collections import Counter,defaultdict
from datetime import datetime
import hashlib
import json
import re
import tarfile

ROOT=Path(__file__).resolve().parent.parent
STUDY=ROOT/"data/cache/pesquisa/estudo"
RUN=ROOT/"data/cache/r35"
PATTERN=re.compile(r"^([0-9a-f]{64})  (.+)$")

def check(condition,message):
    if not condition:
        raise ValueError(message)

def digest(path):
    check(path.is_file() and not path.is_symlink(),str(path))
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def protocol(study=STUDY):
    hashes=[]
    chronology=[]
    for line in (study/"PROTOCOL.sha256").read_text().splitlines():
        m=PATTERN.fullmatch(line)
        if m:
            check(m[2]=="PROTOCOL.md","unrecognized protocol name")
            hashes.append(m[1])
        else:
            datetime.strptime(line,"%Y-%m-%d %H:%M:%S UTC")
            chronology.append(line)
    check(hashes,"empty protocol")
    h=hashlib.sha256()
    offsets=[]
    size=0
    with (study/"PROTOCOL.md").open("rb") as f:
        for line_num,line in enumerate(f,1):
            h.update(line)
            size+=len(line)
            if len(offsets)<len(hashes) and h.hexdigest()==hashes[len(offsets)]:
                offsets.append(dict(sha256=h.hexdigest(),line=line_num,bytes=size))
    check(len(offsets)==len(hashes),f"prefix {len(offsets)+1} missing or out of sequence")
    check(h.hexdigest()==hashes[-1],"protocol contains unrecorded suffix")
    return dict(prefixes=offsets,dates=chronology,verified=len(offsets),final=h.hexdigest())

def ledger(study=STUDY):
    path=study/"ledger.jsonl"
    names=Counter()
    lines=defaultdict(list)
    ordered=[]
    with path.open("rb") as f:
        for idx,b in enumerate(f,1):
            d=json.loads(b)
            check(isinstance(d.get("nome"),str) and d["nome"],f"missing name at {idx}")
            datetime.fromisoformat(d["quando"])
            names[d["nome"]]+=1
            lines[d["nome"]].append(idx)
            ordered.append(hashlib.sha256(b).digest())
    check(ordered,"empty ledger")
    return dict(lines=len(ordered),file_sha256=digest(path),
                ordered_digest=hashlib.sha256(b"".join(ordered)).hexdigest(),
                names=len(names),duplicate_names={k:lines[k] for k,v in names.items() if v>1})

# Bytes verified against pesquisa/estudo in the received research-open.tar.
# This locally recorded comparison is not an external timestamp.
ORIGINAL={
    "ledger.jsonl":(269594,"285b9aeb098c87b8c907704c1aaf20a4c7d42b063cc261d50b4fc5371f2f6adc"),
    "PROTOCOL.md":(65133,"339ea067ff2ee28eff75cefe183aa1974f0fe1563f2cbcc35a1b0002f1336eb9"),
    "PROTOCOL.sha256":(2364,"e06761950daebe61fce53d2106ebb18798305e8b756f5b47ce94f467503ab38c"),
}

def originals(study=STUDY):
    result={}
    for name,(n,expected) in ORIGINAL.items():
        p=study/name
        check(p.is_file() and not p.is_symlink(),"bad study file "+name)
        with p.open("rb") as f:
            old=f.read(n)
        check(len(old)==n and hashlib.sha256(old).hexdigest()==expected,"changed initial segment of "+name)
        result[name]=dict(bytes=n,sha256=expected,lines=old.count(b"\n"))
    return result

def extension(old,current,study=STUDY):
    """Verify only growth relative to a separately preserved local report."""
    history=old["protocol"]["prefixes"]
    check(history and current["protocol"]["prefixes"][:len(history)]==history,"changed protocol history")
    before=old["ledger"]
    check(0<before["lines"]<=current["ledger"]["lines"],"truncated ledger")
    content=hashlib.sha256()
    chain=hashlib.sha256()
    with (study/"ledger.jsonl").open("rb") as f:
        for line in range(before["lines"]):
            b=f.readline()
            check(b,"missing line in ledger "+str(line+1))
            content.update(b)
            chain.update(hashlib.sha256(b).digest())
    check(content.hexdigest()==before["file_sha256"] and chain.hexdigest()==before["ordered_digest"],
          "prior ledger lines changed or reordered")
    check(old["fixed"]==current["fixed"],"changed program set or private guide")
    for field in ["archives","without_original_manifest"]:
        check(field in old and field in current,"both verifications need the archived files")
        for key,v in old[field].items():
            check(current[field].get(key)==v,"changed or missing snapshot "+key)
    return dict(ledger_lines=before["lines"],protocol_prefixes=len(history),archives=len(old["archives"]))

def readlist(path):
    out={}
    for line in path.read_text().splitlines():
        m=PATTERN.fullmatch(line)
        check(m,f"format in {path}")
        name=m[2]
        check(name not in out and not PurePosixPath(name).is_absolute() and
              ".." not in PurePosixPath(name).parts,f"invalid name {name}")
        out[name]=m[1]
    check(out,f"empty manifest {path}")
    return out

def frozen_files(archives,path):
    tag=path.name.removesuffix("-freeze.sha256")
    name="H37-P35" if tag=="h37" else tag
    src=archives/(name+".tar")
    wanted=readlist(path)
    manifests={path.name:digest(path)}
    if tag=="h37":
        other=RUN/"short-freeze.sha256"
        second=readlist(other)
        check(not wanted.keys() & second.keys(),"overlap in H37/P35 manifests")
        wanted.update(second)
        manifests[other.name]=digest(other)
    check(src.is_file() and not src.is_symlink(),str(src))
    found={}
    with tarfile.open(src,"r|") as tf:
        for file in tf:
            if file.isdir():continue
            p=PurePosixPath(file.name)
            check(not p.is_absolute() and ".." not in p.parts and file.name not in found,
                  f"unexpected member in {src}: {p}")
            if file.islnk():
                found[file.name]=found[file.linkname]
                continue
            check(file.isfile(),f"non-regular entry {file.name}")
            with tf.extractfile(file) as f:
                h=hashlib.sha256()
                while block:=f.read(1<<20):
                    h.update(block)
                found[file.name]=h.hexdigest()
    mismatches=[k for k,h in wanted.items() if found.get(k)!=h]
    extra=[k for k in found if k not in wanted]
    check(not mismatches,f"{tag}: missing or modified {mismatches}")
    check(not extra,f"unlisted members in {src}")
    return dict(entries=len(found),verified=len(wanted),manifests=manifests,
                filename=src.name,archive=digest(src))

def current():
    # A small, explicit list of files. Never traverse locations read from a manifest.
    binaries=readlist(RUN/"binaries.sha256")
    for k,h in binaries.items():
        check(PurePosixPath(k).parent==PurePosixPath("data/cache/r35/frozen-build"),"unexpected binary root")
        check(digest(ROOT/k)==h,f"changed frozen binary {k}")
    pdf=ROOT/"docs/metodologia/SHA256SUMS"
    expected=readlist(pdf)
    check(len(expected)==1,"expected a single private guide")
    for k,h in expected.items():
        check(PurePosixPath(k).name==k and k.endswith(".pdf"),"unexpected guide")
        check(digest(pdf.parent/k)==h,"guide changed")
    return dict(binaries=len(binaries),private_guide=list(expected.values())[0])

def main():
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--frozen",type=Path,help="directory containing the local .tar snapshots")
    cmd.add_argument("--write",type=Path,help="create a new local verification receipt")
    cmd.add_argument("--previous",type=Path,action="append",default=[],help="also verify extension of an earlier full report (requires --frozen)")
    args=cmd.parse_args()
    data=dict(protocol=protocol(),ledger=ledger(),fixed=current(),originals=originals())
    print("intact original protocol and",data["originals"]["ledger.jsonl"]["lines"],"initial ledger entries")
    print(data["protocol"]["verified"],"complete protocol prefixes")
    print(data["ledger"]["lines"],"ledger entries,",data["ledger"]["names"],"distinct names")
    if args.frozen:
        files=sorted(RUN.glob("*-freeze.sha256"))
        check(files,"no local manifests")
        if args.frozen.is_symlink():raise ValueError("unexpected link to snapshot directory")
        pairs=data["archives"]={}
        check({f.name for f in files} >= {"h37-freeze.sha256","short-freeze.sha256"},"missing H37/P35")
        for f in files:
            if f.name!="short-freeze.sha256":
                pairs[f.name]=frozen_files(args.frozen,f)
        covered={k for pair in pairs.values() for k in pair["manifests"]}
        check(covered=={p.name for p in files},"unused manifests")
        remainder={p.name for p in args.frozen.glob("*.tar")}-{d["filename"] for d in pairs.values()}
        check(remainder <= {"pre-audit-native.tar"},f"unexpected archives {remainder}")
        data["without_original_manifest"]={k:digest(args.frozen/k) for k in sorted(remainder)}
        print(len(pairs),"archives,",sum(v["verified"] for v in pairs.values()),"matched members")
        print(len(covered),"manifests and",len(remainder),"separate archive(s) without original manifest")
    if args.previous:
        check(args.frozen,"--previous needs --frozen")
        data["preserved"]={}
        for path in args.previous:
            key=digest(path)
            check(key not in data["preserved"],"repeated verification report")
            prior=extension(json.loads(path.read_bytes()),data)
            data["preserved"][key]=prior
            print("unchanged earlier entries:",prior["ledger_lines"],"and archives:",prior["archives"])
    if args.write is not None:
        with args.write.open("x",encoding="utf-8") as f:
            json.dump(data,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
            f.write("\n")

if __name__=="__main__":
    main()
