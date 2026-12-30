#!/usr/bin/env bash
# Check a new package without weather data. Run from the project root and
# supply a new working directory outside the repository.
set -euo pipefail
umask 077
repo=$(pwd -P)
name=$(python3 -I -B - <<'PY'
from pathlib import Path
import re,tomllib
pkg=tomllib.loads(Path("crates/probability-flux/Cargo.toml").read_text())["package"]
assert pkg["name"]=="probability-flux" and re.fullmatch(r"\d+\.\d+\.\d+",pkg["version"])
print(pkg["name"]+"-"+pkg["version"])
PY
)
archive=$repo/data/cache/packages/en-US/$name.tar.gz
work=$(realpath -m "${1:?dedicated test directory}")
if [[ "$work/" == "$repo/"* ]]; then
    echo "Select a new directory outside the project." >&2
    exit 1
fi
mkdir "$work"
test -d "$repo/formal/.lake/packages/mathlib"
(cd "$(dirname "$archive")" && sha256sum -c "$name.tar.gz.sha256")
tar -xzf "$archive" --no-same-owner -C "$work"
cd "$work/$name"
sha256sum --quiet -c SHA256SUMS
export CARGO_HOME="$work/empty-home" CARGO_TARGET_DIR="$work/build"
export CARGO_NET_OFFLINE=true
mkdir -p "$CARGO_HOME" formal/.lake
ln -s "$repo/formal/.lake/packages" formal/.lake/packages
cargo tree --offline --locked
cargo fmt --all --check
cargo test --release --locked --offline
cargo test --release --locked --offline --features research
cargo clippy --release --offline --locked --all-targets --features research -- -D warnings
(cd formal && lake build Formal && lake env lean Axioms.lean)
cargo test --offline --locked --release --test flux_reference -- --ignored --nocapture
cargo build --offline --locked --release --bin probability-flux --example known_law
dir="$CARGO_TARGET_DIR/release"
p=$dir/probability-flux
"$dir/examples/known_law" >"$work/known.csv"
"$dir/examples/known_law" --stress >"$work/shift.csv"
"$p" fit 500 examples/train.tsv "$work/example.flux"
"$p" inspect "$work/example.flux"
"$p" predict "$work/example.flux" examples/input.tsv "$work/example.tsv"
"$p" bounds "$work/example.flux" examples/input.tsv examples/revised.tsv quantile 0.5 "$work/median.tsv"
"$p" bounds "$work/example.flux" examples/input.tsv examples/revised.tsv cdf 19.5 "$work/cold.tsv"
test "$(wc -l < "$work/example.tsv")" = 4
"$p" explain "$work/example.flux" examples/input.tsv 0.5 "$work/parts.tsv"
python3 -I -B - "$work" <<'PY'
import csv,math,sys
from pathlib import Path
def rows(name):
    with (Path(sys.argv[1]) / name).open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))
a=rows("example.tsv")
b=rows("parts.tsv")
assert len(a)==len(b)==3
for old,new in zip(a,b):
    assert all(old[k]==new[k] for k in ("series","issued","valid","received"))
    assert float(new["adjusted"])==float(old["median"]) and float(new["probability"])==.5
    assert abs(float(new["residual"]))<1e-10
    assert math.isclose(sum(float(new[k]) for k in ("pilot","part.const","part.sign")),float(old["median"]),abs_tol=1e-10,rel_tol=0.)
PY
"$p" events "$work/example.flux" examples/input.tsv 16 24 0.025 "$work/events.tsv"
awk -F '\t' '
    NR==FNR { if(FNR>1) {k[FNR]=$1 FS $2 FS $3 FS $4;q[FNR]=$12} next }
    FNR==1 { if($11!="threshold") exit 1;next }
    {
        if (NF!=11||k[FNR]!=($1 FS $2 FS $3 FS $4)||$5!=16||$6!=24||$10!=0.025) exit 1
        d=$7+$8+$9-1; t=$11-q[FNR]
        if (d*d>1e-24||t*t>1e-24||$7<0||$8<=0||$9<=0) exit 1
    }
    END {if(FNR!=4)exit 1}
' "$work/example.tsv" "$work/events.tsv"
# A region query returns two witnesses per row even for a degenerate
# interval. Check keys, order and bounds.
for f in median cold; do
  test "$(wc -l < "$work/$f.tsv")" = 7
  awk -F '\t' -v kind="$f" '
    NR == FNR { if (FNR > 1) { k=FNR-1; id[k]=$1 FS $2 FS $3; m[k]=$10 } next }
    FNR == 1 { if ($7 != "side" || $8 != "value") exit 1; next }
    {
      i=int(FNR/2)
      if (NF!=12 || ($1 FS $2 FS $3)!=id[i] || $4>$2 || $8 !~ /^-?[0-9]+([.][0-9]+)?$/) exit 1
      if (kind=="median" && ($5!="quantile" || $6!=0.5)) exit 1
      if (kind=="cold" && ($5!="cdf" || $6!=19.5 || $8<0 || $8>1)) exit 1
      if ((FNR%2)==0) { if ($7!="low") exit 1; low=$8 }
      else if ($7!="high" || low>$8 || (kind=="median" && (low>m[i] || m[i]>$8))) exit 1
    }
  ' "$work/example.tsv" "$work/$f.tsv"
  cat "$work/$f.tsv"
done
# Each documented example has its own main function and output.
mkdir -p "$work/cliente/src/bin"
python3 -I -B - "$work/cliente/src/bin" <<'PY'
from pathlib import Path
import re,sys
samples = re.findall(r"^```rust\n(.*?)^```$", Path("README.md").read_text(), re.S|re.M)
assert len(samples) >= 2
for j,text in enumerate(samples):
    assert text.count("fn main()") == 1
    with (Path(sys.argv[1]) / f"cliente{j}.rs").open("x") as f:
        f.write(text)
PY
cat >"$work/cliente/Cargo.toml" <<EOF
[package]
name = "teste-de-uso"
version = "0.0.0"
edition = "2021"
publish = false

[dependencies]
probability-flux = { path = "../$name" }
[workspace]
EOF
(
    cd "$work/cliente"
    cargo generate-lockfile --offline
    for src in src/bin/*.rs; do
        cargo run --release --locked --offline --bin "$(basename "$src" .rs)"
    done
)
sha256sum --quiet -c SHA256SUMS
echo "OK pacote isolado, clientes externos e provas"
