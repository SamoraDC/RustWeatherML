"""Build a source-only local archive. Allowlist, fixed timestamps and self-check.
Run from the repository root under a private umask. Never include local caches.
"""
from pathlib import Path
import gzip
import hashlib
import io
import subprocess
import sys
import tarfile
import tempfile
import tomllib

ROOT=Path(__file__).resolve().parents[2]
CRATE=ROOT/"crates/probability-flux"
STUDY=Path(__file__).resolve().parent
FORMAL=ROOT/"formal"
PROOFS=["Flux","FluxOracle","FluxRisk","FluxStability","FluxExact","FluxShift","FluxEnvelope","FluxFit","FluxTail","FluxLabels","FluxParts"]
RUST=["src/"+x+".rs" for x in ["lib","distribution","risk","learn","format","shift","envelope","stability","labels","parts","bin/probability-flux"]]
RUST+=["tests/command.rs","tests/learning.rs","tests/labels.rs","examples/known_law.rs",
       "examples/input.tsv","examples/revised.tsv","examples/train.tsv","Cargo.toml"]
GUIDE=f"""## Verify this standalone package

The archive includes source code, the command-line program, tests, three synthetic tables, and the {len(PROOFS)} Lean modules associated with this library. It excludes weather forecasts, real receipts, trained models, user data, the advisory guide, and Lean dependencies. The Rust learning code builds without third-party crates.

```bash
sha256sum -c SHA256SUMS
cargo test --offline --release --locked
cargo test --offline --release --locked --features research
```

To verify the mathematical specification, use Lean and Lake at the version in `formal/lean-toolchain` with the dependencies in `formal/lake-manifest.json`. A new machine may need to download those external proof dependencies. Once they are available, run these commands from the package directory.

```bash
(cd formal && lake build Formal && lake env lean Axioms.lean)
cargo test --release --offline --locked --test flux_reference -- --ignored --nocapture
```

The proofs hold under the assumptions stated in the modules. Comparing Rust with Lean's rational arithmetic tests a finite sample of cases. It cannot verify every floating-point operation or measure performance on future forecasts. See the specifications for the [known-distribution control](study/known-law.md), [sensitivity analysis](study/shift.md), and [optimization bound](study/optimizer.md). These synthetic verification designs provide neither external certification nor permission to publish.

To use this directory as a dependency in another program, set `path` to the name of the extracted directory. The fit learns a correction to an initial distribution, so you must supply its center and spread. The model cannot simulate the atmosphere from initial conditions.
"""

def digest(b):
    return hashlib.sha256(b).hexdigest()

def source(p):
    if not p.is_file() or p.is_symlink() or p.stat().st_size>1<<20:
        raise ValueError(p)
    return p.read_bytes()

def isolated_crate(crate,files):
    content={key:source(crate/key) for key in files}
    details=tomllib.loads(content["Cargo.toml"].decode())
    assert not details.get("dependencies") and details["package"]["publish"] is False
    prefix=details["package"]["name"]+"-"+details["package"]["version"]
    content["Cargo.toml"]+=b"\n[workspace]\n"
    content["rustfmt.toml"]=source(ROOT/"rustfmt.toml")
    with tempfile.TemporaryDirectory() as tmp:
        t=Path(tmp)
        (t/"Cargo.toml").write_bytes(content["Cargo.toml"])
        (t/"src").mkdir()
        (t/"src/lib.rs").write_bytes(b"")
        subprocess.run(["rtk","proxy","cargo","generate-lockfile","--offline"],cwd=t,check=True)
        content["Cargo.lock"]=source(t/"Cargo.lock")
        assert len(tomllib.loads(content["Cargo.lock"].decode())["package"])==1
    return prefix,content

def formal_sources(content,proofs,extra=()):
    for key in ["Axioms.lean","lean-toolchain","lakefile.toml","lake-manifest.json",*extra]:
        content["formal/"+key]=source(FORMAL/key)
    for p in proofs:
        sub="Formal/"+p+".lean"
        content["formal/"+sub]=source(FORMAL/sub)
    content["formal/Formal.lean"]="".join("import Formal."+x+"\n" for x in proofs).encode()

def make():
    prefix,content=isolated_crate(CRATE,RUST)
    content["tests/flux_reference.rs"]=source(ROOT/"tests/flux_reference.rs")
    formal_sources(content,PROOFS,["FluxReplay.lean"])
    for p in ["known-law.md","shift.md","envelope.md","optimizer.md","label-revisions.md","contributions.md","rare-probability.md","rare_grid.rs","rare_check.py"]:
        content["study/"+p]=source(STUDY/p)
    doc=source(CRATE/"README.md").decode()
    doc=doc.replace("../../formal/","formal/").replace("../RustWeatherML/crates/probability-flux","../"+prefix)
    # The standalone package omits both weather-study protocols.
    start=doc.index("[H51](../../research/")
    end=doc.index(". ",doc.index("[H51a](../../research/",start))+2
    doc=doc[:start]+doc[end:]
    assert "../../" not in doc
    content["README.md"]=(doc.rstrip()+"\n\n"+GUIDE).encode()
    content["README.md"]+="""
## Reproduce the tail probability tests

This additional check uses Rust and Python 3 with the standard library. Use a new test directory. The program checks probability masses, exceedance probabilities, upper quantiles, and extended-precision constants.

```bash
mkdir numeric-case
rustc --edition 2021 --crate-name probability_flux --crate-type lib -O src/lib.rs -o numeric-case/libprobability_flux.rlib
rustc --edition 2021 -O --extern probability_flux=numeric-case/libprobability_flux.rlib study/rare_grid.rs -o numeric-case/grid
numeric-case/grid > numeric-case/cases.csv
python3 -I -B study/rare_check.py 060 numeric-case
```
""".encode()
    return archive(prefix,content)

def archive(prefix,content):
    for name,b in content.items():
        assert not any(t in b for t in (b"/home/",b"/data/cache/",b"BEGIN PRIVATE"))
        assert not name.startswith("/") and ".." not in Path(name).parts
    content["SHA256SUMS"]="".join(digest(content[k])+"  "+k+"\n" for k in sorted(content)).encode()
    buf=io.BytesIO()
    with gzip.GzipFile(fileobj=buf,mode="wb",mtime=0) as compressed:
        with tarfile.open(mode="w",fileobj=compressed,format=tarfile.USTAR_FORMAT) as tar:
            for key,data in sorted(content.items()):
                info=tarfile.TarInfo(prefix+"/"+key)
                info.size=len(data)
                info.mode=0o600
                tar.addfile(info,io.BytesIO(data))
    with tarfile.open(mode="r:gz",fileobj=io.BytesIO(buf.getvalue())) as src:
        for item in src.getmembers():
            assert item.isreg()
            assert src.extractfile(item).read()==content[item.name[len(prefix)+1:]]
        assert len(src.getmembers())==len(content)
    return prefix,buf.getvalue(),len(content)

def main(dest,builder=make):
    prefix,b,n=builder()
    dest.mkdir(parents=True,exist_ok=True,mode=0o700)
    name=prefix+".tar.gz"
    line=digest(b)+"  "+name+"\n"
    for out,wanted in [(dest/name,b),(dest/(name+".sha256"),line.encode())]:
        if out.exists() or out.is_symlink():
            if not out.is_file() or out.is_symlink() or out.read_bytes()!=wanted:
                raise SystemExit("Refusing to change "+str(out))
        else:
            with out.open("xb") as f:
                f.write(wanted)
    print(line.strip(),len(b),"bytes,",n,"files")

if __name__=="__main__":
    assert __debug__
    main(Path(sys.argv[1]) if len(sys.argv)==2 else ROOT/"data/cache/packages/en-US")
