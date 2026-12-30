"""Validate a V2 bulletin and replay the publisher with no network or live writes."""
import argparse
from pathlib import Path
import json
import re
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = Path("data/predictions")
LATEST = PREDICTIONS / "latest.json"
START, END = ("<!-- BEGIN:LIVE_PREDICTIONS -->", "<!-- END:LIVE_PREDICTIONS -->")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(root):
    row = json.loads((root / LATEST).read_bytes())
    require(row["model_contract_version"] == "2.0.0", "expected V2 forecast")
    require(row["n_cities"] == 14 and row["n_successful"] > 0 and
            row["n_successful"] + row["n_failed"] == 14 and
            len(row["cities"]) == len({c["city"] for c in row["cities"]}) == row["n_successful"]
            and len(row["failures"]) == row["n_failed"], "invalid city coverage")
    index = json.loads((root / PREDICTIONS / "index.json").read_bytes())
    files = sorted(p.name for p in (root / PREDICTIONS).glob("*.json")
                   if p.name not in {"latest.json", "index.json"})
    require(files and index["files"] == files and index["count"] == len(files), "invalid forecast index")
    require((root / PREDICTIONS / files[-1]).read_bytes() == (root / LATEST).read_bytes(),
            "latest forecast differs from newest snapshot")
    return row


def static_content(page):
    require(page.count(START) == page.count(END) == 1 and page.index(START) < page.index(END),
            "ambiguous README markers")
    header, tail = page.split(START)
    return re.sub(r"(?m)^> Auto-updated every 3 h via GitHub Actions .*", "", header), tail.split(END)[1].removesuffix("\n")


def replay(binary):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = (ROOT / "README.md").read_text()
        (root / "README.md").write_text(source)
        subprocess.run([binary, "--project-root", root, "--from-cache", ROOT / LATEST], check=True)
        validate(root)
        require((root / LATEST).read_bytes() == (ROOT / LATEST).read_bytes(), "V2 JSON round trip changed bytes")
        output = (root / "README.md").read_text()
        require(static_content(source) == static_content(output), "README text lost")
        require("Drift measurements are unavailable for this run." in output, "cached drift mislabeled")
        for name in ("index.html", "grafana_dashboard.json", "README.md"):
            path = Path("docs/dashboard") / name
            require((root / path).read_bytes() == (ROOT / path).read_bytes(), f"dashboard changed: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    static_content((ROOT / "README.md").read_text())
    row = validate(ROOT)
    if args.replay:
        replay(args.replay.resolve(strict=True))
    print(f"V2 verified for {row['n_successful']} cities at {row['generated_at_utc']}")
