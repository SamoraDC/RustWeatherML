#!/usr/bin/env bash
# Verify a clean standalone build, its Lean fragment and out-of-process exchange.
# The second argument points at an already verified, unpacked probability-flux run.
set -euo pipefail
umask 077
repo=$(pwd -P)
name=forecast-audit-0.2.0
parent=$repo/data/cache/packages/en-US
arc="$parent/$name.tar.gz"
work=${1:?new destination outside this repository}
flux=${2:?isolated probability-flux demonstration directory}
[[ "$work" = /* && "$work" != "$repo"/* && "$flux" = /* ]]
test -f "$flux/example.tsv"
mkdir "$work"
(cd "$parent" && sha256sum -c "$name.tar.gz.sha256")
tar -xzf "$arc" --no-same-owner -C "$work"
cd "$work/$name"
sha256sum --quiet -c SHA256SUMS
export CARGO_HOME="$work/empty-home" CARGO_TARGET_DIR="$work/build" CARGO_NET_OFFLINE=true
mkdir -p "$CARGO_HOME" formal/.lake
ln -s "$repo/formal/.lake/packages" formal/.lake/packages
cargo tree --offline --locked
cargo fmt --all --check
cargo test --offline --locked --release -- --nocapture
cargo clippy --offline --locked --release --all-targets -- -D warnings
(cd formal && lake build Formal && lake env lean Axioms.lean)
p="$CARGO_TARGET_DIR/release/forecast-audit"
"$p" sequential 1036800 examples/sequential/{campaign,reference,challenger,readings}.tsv > "$work/prefix.tsv"
cmp "$work/prefix.tsv" examples/sequential/result.tsv
python3 -I -B study/check_sequential.py "$p" "$work/prospective"
"$p" 528 0.5 1 examples/{plan,reference,challenger,readings}.tsv > "$work/demo.tsv"
"$p" 528 0.5 1 examples/{plan,reference}.tsv "$flux/example.tsv" examples/readings.tsv > "$work/shared.tsv"
# A private, earlier version is only available in the original checkout.
if [[ -f "$repo/data/cache/r35/flux-020-score.tsv" ]]; then
  cmp "$work/shared.tsv" "$repo/data/cache/r35/flux-020-score.tsv"
  echo "OK unchanged score versus 0.2.0"
fi
"$p" 528 0.5 1 examples/plan.tsv "$flux/example.tsv" "$flux/example.tsv" examples/readings.tsv > "$work/same.tsv"
if "$p" 526 0.5 1 examples/{plan,reference}.tsv "$flux/example.tsv" examples/readings.tsv > "$work/bad.tsv" 2>"$work/error"; then
  echo "accepted a premature reading" >&2
  exit 1
fi
test ! -s "$work/bad.tsv"
grep "invalid observation clock" "$work/error"
python3 -I -B "$repo/research/2026-12-29/check_audit.py" "$work" "$flux/example.tsv"
sha256sum --quiet -c SHA256SUMS
echo "OK independent weather audit"
