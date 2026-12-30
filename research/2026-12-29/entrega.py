"""Assemble and check the local reading copy, using only already released aggregates.

The archive has an explicit allowlist. Never recurse into weather or output folders.
The optional portable lab only contains code, a manual and artificial examples.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
from zipfile import ZIP_STORED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
H51 = ROOT / "data/cache/r48/h51"
sys.path.insert(0, str(HERE))
from painel import TRANSLATE, SLUGS

PACKAGES = {
    "probability-flux-0.6.0.tar.gz": "145c5c8165c5239fa5340d072e6194438e0036fc580236896ca048cb9da7d04d",
    "forecast-audit-0.2.0.tar.gz": "4ed1e68d510d333ea0c0c3dac22d76ad9519244f0bf1d12f555c7bf056001b79",
}
SITE = ["RustWeatherML.pdf", "RustWeatherML.html", "Comparacoes.html", "Sinais.html",
        "fontes.json", "painel-fontes.json", "sinais-fontes.json"]
LAB = ["signal_value.rs", "confidence_value.rs", "scale_warning.rs",
       "audit_signal.py", "audit_confidence.py", "audit_scale.py", "sinais.py",
       "sinais.html", "teste_sinais.cjs", "informacao.md", "confianca.md", "aviso-escala.md"]
MODULES = {"SignalRisk", "SignalValue", "ScaleWarning", "NormalRisk", "TransferCost",
           "FluxFit", "FluxStability", "Flux"}
DATE = (2026, 12, 29, 0, 0, 0)


def require(ok, name):
    if not ok:
        raise ValueError(name)


def read(path):
    require(path.is_absolute() and path.resolve() == path and path.is_file(), path)
    return path.read_bytes()


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def manifest(files):
    return "".join(f"{sha(blob)}  {name}\n" for name, blob in sorted(files.items())).encode()


def pack(entries):
    stream = io.BytesIO()
    with ZipFile(stream, "w", compression=ZIP_STORED) as z:
        for name, blob in sorted(entries.items()):
            p = PurePosixPath(name)
            require(not p.is_absolute() and ".." not in p.parts and "\\" not in name, name)
            info = ZipInfo(name, DATE)
            info.create_system = 3
            info.external_attr = 0o100600 << 16
            z.writestr(info, blob)
    raw = stream.getvalue()
    with ZipFile(io.BytesIO(raw)) as z:
        require(z.testzip() is None and z.namelist() == sorted(entries), "ZIP structure")
        for name, blob in entries.items():
            require(z.read(name) == blob, name)
    return raw


def lab():
    # The lab keeps the same relative paths for rustc, Python and the Lean imports.
    files = {str((HERE / f).relative_to(ROOT)): read(HERE / f) for f in LAB}
    for name in ("src/models/numeric.rs", "formal/lean-toolchain", "formal/lakefile.toml",
                 "formal/lake-manifest.json", "formal/Axioms.lean"):
        files[name] = read(ROOT / name)
    imports = set()
    for mod in MODULES:
        name = "formal/Formal/" + mod + ".lean"
        files[name] = read(ROOT / name)
        imports.update(re.findall(r"^import Formal\.(\w+)", files[name].decode(), re.M))
    require(imports <= MODULES, imports - MODULES)
    files["formal/Formal.lean"] = b"import Formal.SignalRisk\nimport Formal.ScaleWarning\n"
    steps = read(HERE / "REPRODUCAO.md").decode().split("## Reproduce the three notes", 1)[1].split("\n## ", 1)[0]
    require(steps.count("~~~") == 0 and "teste_sinais.cjs" in steps, "instructions")
    files["README.md"] = (
        "# Signal lab · RustWeatherML\n\n"
        "The three synthetic examples use no station readings or training weights. "
        "See the three documents in research/2026-12-29 for hypotheses and controls. "
        "Build the simulator locally from the Rust tables. "
        "The commands use Bash, RTK, rustc, Python 3 and Node.js. "
        "If RTK is unavailable, omit the rtk proxy prefix. "
        "The proofs require the Lean and Mathlib versions in the formal directory. "
        "The initial installation may require internet access. "
        "The entry point formal/Formal.lean imports only the eight required modules "
        "through SignalRisk and ScaleWarning. References to the full repository and "
        "its manifests provide context. Use SHA256SUMS in this directory to check "
        "file integrity before running the examples.\n\n"
        "## Reproduce the three notes" + steps
    ).encode()
    files["SHA256SUMS"] = manifest(files)
    return pack(files)


def check_inputs(files):
    refs = {}
    for record, output in (("fontes.json", None), ("painel-fontes.json", "Comparacoes.html"),
                           ("sinais-fontes.json", "Sinais.html")):
        obj = json.loads(files[record])
        if output:
            require(obj["html"] == sha(files[output]), output)
            if output == "Sinais.html":
                require(obj["artificial"] and obj["settings"] == [26, 201], record)
            else:
                require(obj["stage"] == "final" and obj["views"] == 8, record)
            obj = obj["inputs"]
        else:
            for name in ("RustWeatherML.html", "RustWeatherML.pdf"):
                require(obj.pop(name) == sha(files[name]), name)
        for key, digest in obj.items():
            require(key.startswith(("data/cache/r35/", "data/cache/r48/", "research/2026-12-29/"))
                    and ".." not in PurePosixPath(key).parts, key)
            require(refs.setdefault(key, digest) == digest, key)
    for key, digest in refs.items():
        require(sha(read(ROOT / key)) == digest, key)
    for name in ("station-lead.csv", "verdict.json", "verdict-second.json", "cost.json"):
        require(str((H51 / name).relative_to(ROOT)) in refs, name)
    require(re.findall(rb'<section id="p(\d+)">', files["RustWeatherML.html"])
            == [str(i).encode() for i in range(1, 43)], "missing report pages")
    return len(refs)


def results(files):
    v = json.loads(read(H51 / "verdict.json"))
    v2 = json.loads(read(H51 / "verdict-second.json"))
    gate = v["decision_gate"]
    require(not gate["release"] and v2["decision"]["release"] is False
            and v2["decision"]["failed"] == sorted(gate["failed"]), "rejection mismatch")
    items = []
    for group in ("mae", "crps", "joint"):
        for name, ok in gate["checks"][group].items():
            require(isinstance(ok, bool) and ok == (group + "." + name not in gate["failed"]), name)
            items.append([group, name, TRANSLATE[name], "Passed" if ok else "Failed"])
    require(len(items) == 40 and len(gate["failed"]) == 32, "gate")
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["group", "id", "criterion", "result"])
    writer.writerows(items)
    files["criterios.csv"] = buffer.getvalue().encode()
    for name in ("station-lead.csv", "week-contributions.csv"):
        files[name] = read(H51 / name)
    cells = list(csv.DictReader(io.StringIO(files["station-lead.csv"].decode())))
    weeks = list(csv.DictReader(io.StringIO(files["week-contributions.csv"].decode())))
    require(len(cells) == 42 and {(c["station"], int(c["lead_days"])) for c in cells}
            == {(s, h) for s in SLUGS for h in (1, 2, 3)}, "calendar")
    require(sum(int(c["pairs"]) for c in cells) == v2["paired_rows"] == 124971
            and sum(int(c["scheduled"]) for c in cells) == v2["scheduled"] == 127008, "counts")
    require([int(c["week"]) for c in weeks] == list(range(1, 19))
            and weeks[0]["start_utc"] == "2025-09-28" and weeks[-1]["last_date_utc"] == "2026-01-31",
            "weekly schedule")
    rows = []
    for metric in ("mae", "crps"):
        primary = v["primary"][metric]["all"]
        contributions = [float(w[metric + "_contribution_pct"]) for w in weeks]
        require(all(abs(a-b) < 1e-10 for a, b in zip(contributions, primary["by_week"], strict=True))
                and abs(math.fsum(contributions)/18 - primary["gain"]) < 1e-10, metric)
        for key, role in (("mean_a", "lagged"), ("mean_b", "full")):
            require(abs(primary[key] - v["metrics"][role][metric]) < 1e-10, key)
        rows.append((f'<tr><th scope="row">{metric.upper()}</th><td>{primary["mean_a"]:.5f}</td>'
                     f'<td>{primary["mean_b"]:.5f}</td><td>{primary["gain"]:+.3f}%</td></tr>')
                    .replace("-", "−"))
    demo = json.loads(read(ROOT / "data/cache/r35/information-value/confidence.json"))
    require(demo["cases"] == 400 and demo["previous_weather_used"] is False, "simulation")
    cost = json.loads(read(H51 / "cost.json"))
    require(cost["post_hoc"] and not cost["release"] and cost["mode"] == "separated", "cost scope")
    ratios = []
    for stage in ("train", "open"):
        row = cost["stages"][stage]
        require(row["linear"] < 0 < row["quadratic"], stage)
        require(abs(row["base"] + row["linear"] + row["quadratic"] - row["score"]) < 1e-10, stage)
        ratios.append(-row["linear"] / row["quadratic"])
    require(ratios[0] > 1 > ratios[1], "cost conclusion")
    values = dict(treino=f"{ratios[0]:.2f}",
                  estudo=f"{ratios[1]:.2f}",
                  linhas="\n".join(rows), acertos=len(items) - len(gate["failed"]),
                  cidades=gate["both_cities"], semanas=gate["both_weeks"],
                  ganho=f'+{demo["crps_gain"]:.3f}')
    html = read(HERE / "inicio.html").decode()
    for k, val in values.items():
        token = "@@" + k + "@@"
        require(html.count(token) == 1, k)
        html = html.replace(token, str(val))
    require("@@" not in html and all(t not in html for t in ("http:", "https:", "file:", "<script", "url(")),
            "landing page")
    files["Inicio.html"] = html.encode()


def assemble(destination, check_only):
    require(destination.is_dir() and destination.resolve() == destination, destination)
    files = {name: read(destination / name) for name in SITE}
    n = check_inputs(files)
    results(files)
    for name, digest in PACKAGES.items():
        files[name] = read(ROOT / "data/cache/packages/en-US" / name)
        require(sha(files[name]) == digest, name)
    files["Experimentos-sinais.zip"] = lab()
    files["SHA256SUMS"] = manifest(files)
    for target in re.findall(rb'href="([^"]+)"', files["Inicio.html"]):
        name, _, fragment = target.decode().partition("#")
        require(name in files, name)
        if fragment:
            require(('id="' + fragment + '"').encode() in files[name], fragment)
    archive = "RustWeatherML-local.zip"
    files[archive] = pack(files)
    for name, blob in files.items():
        path = destination / name
        if not check_only and not path.exists():
            with path.open("xb") as out:
                out.write(blob)
        require(read(path) == blob, name)
    print("Verified", n, "inputs,", len(files), "files on disk, 42 sections, 40 checks, 18 weeks")
    print(archive, len(files[archive]), sha(files[archive]))


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("create", "verify"):
        raise SystemExit("entrega.py create|verify DIRECTORY")
    assemble(Path(sys.argv[2]).absolute(), sys.argv[1] == "verify")
