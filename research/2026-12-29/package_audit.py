"""Offline, source-only distribution of the independent verifier."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from package_flux import ROOT, STUDY, source, isolated_crate, formal_sources, archive, main

FILES = ["Cargo.toml","README.md","src/decimal.rs","src/lib.rs","src/reading.rs","src/main.rs",
         "tests/independent.rs","tests/contract.rs","examples/plan.tsv","examples/reference.tsv",
         "examples/challenger.tsv","examples/readings.tsv"]

FILES+=["src/sequential.rs","tests/sequential.rs"]
FILES+=["examples/sequential/"+n+".tsv" for n in ["campaign","reference","challenger","readings","result"]]

def make():
    prefix,content=isolated_crate(ROOT/"crates/forecast-audit",FILES)
    formal_sources(content,["QuantileAudit","SensorGaps","Evidence","Sequential"])
    content["study/sequential.md"]=source(STUDY/"sequential.md").replace(b"../../formal/",b"../formal/").replace(b"[Exact](../formal/Formal/Exact.lean)",b"Exact")
    content["study/check_sequential.py"]=source(STUDY/"check_sequential.py")
    content["study/independent-wis.md"]=source(STUDY/"independent-wis.md")
    content["README.md"]+="""

## Verify the distribution

```bash
rtk proxy sha256sum -c SHA256SUMS
rtk cargo test --release --locked --offline
(cd formal && rtk proxy lake build Formal && rtk proxy lake env lean Axioms.lean)
```

The mathematical proofs are in [QuantileAudit](formal/Formal/QuantileAudit.lean), [SensorGaps](formal/Formal/SensorGaps.lean), [Evidence](formal/Formal/Evidence.lean), and [Sequential](formal/Formal/Sequential.lean). Install the required Lean and Mathlib dependencies to build them.

You can also check the [sequential rule](study/sequential.md) separately. Once the binary is built, run `python3 -I -B study/check_sequential.py target/release/forecast-audit new-directory`. The program generates synthetic examples and checks every output row against a calculation using rational arithmetic.

The [specification](study/independent-wis.md) describes the origins and limits of the test. The files contain no weather observations or real forecasts.
""".encode()
    return archive(prefix,content)

if __name__=="__main__":
    assert __debug__
    main(Path(sys.argv[1]) if len(sys.argv)==2 else ROOT/"data/cache/packages/en-US", make)
