"""Identify inputs already present at the start of the open experiment.

Only the trusted research-open.tar from this study is accepted. No extraction
and no enumeration of other directories. No model or result is inspected.
"""
from pathlib import Path
import hashlib
import json
import sys
import tarfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify import check,digest

ARCHIVE="15c6282de57cbe2c7e424f18827dcf2fe8fadba058298bc2d762485076039555"
BASE="pesquisa/dados/explora_ms/"
NAMES=("CC G_cape G_cloud G_dew I_cloud I_dew I_gust I_pres I_rad I_wd "
       "I_ws P PL RH SR T TL WD WG WS obs").split()
TARGETS={BASE+n+".npy" for n in NAMES}|{BASE+"meta.json","pesquisa/estudo/s18/joint.npz"}

def examine(archive):
    check(archive.resolve()==archive and digest(archive)==ARCHIVE,"unexpected incoming archive")
    names={}
    with tarfile.open(archive,mode="r:") as source:
        for member in source:
            name=member.name
            if name not in TARGETS:
                continue
            check(name not in names and member.isfile() and member.size>0,"invalid or repeated file")
            with source.extractfile(member) as stream:
                h=hashlib.file_digest(stream,"sha256").hexdigest()
            names[name]={"bytes":member.size,"sha256":h}
    check(set(names)==TARGETS,"missing inputs in the original archive")
    return dict(origin=ARCHIVE,inputs=names)

if __name__=="__main__":
    archive=Path(sys.argv[1]).absolute()
    target=Path(__file__).with_name("snapshot_inputs.json")
    data=examine(archive)
    text=json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n"
    if target.exists():
        check(not target.is_symlink() and target.read_text()==text,"different input reference")
    else:
        with target.open("x") as f:f.write(text)
    print(len(data["inputs"]),"locked open inputs",sum(t["bytes"] for t in data["inputs"].values()),"bytes",digest(target))
