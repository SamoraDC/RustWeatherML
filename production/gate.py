"""Read-only release checks. Only a reviewed change to active.json selects a model."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ("v3", "v4")
BASELINE = "production/v2.sha256"
PACKAGE = ("review.json", "transition.json", "protocol.md", "metrics.json", "bundle.json.gz")
RUNTIME = "target/release/daily_predictions"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    path = ROOT / path
    require(path.resolve() == path and path.is_file(), f"missing or indirect file {path}")
    return path.read_bytes()


def digest(path):
    return hashlib.sha256(read(path)).hexdigest()


def distinct(pairs):
    require(len(pairs) == len(dict(pairs)), "duplicate JSON field")
    return dict(pairs)


def load(path):
    obj = json.loads(read(path), object_pairs_hook=distinct)
    require(type(obj) is dict, f"expected object in {path}")
    return obj


def verify_v2():
    names = set()
    for row in read(BASELINE).decode().splitlines():
        expected, path = row.split("  ")
        require(re.fullmatch(r"models/[a-z0-9_]+\.(bin|json)", path) and path not in names,
                "invalid V2 manifest entry")
        names.add(path)
        require(digest(path) == expected, f"V2 artifact changed: {path}")
    contract = load("models/production_contract.json")
    require(contract["version"] == "2.0.0", "wrong V2 contract")
    required = {"production_contract", "features_schema", "drift_reference", "climatology",
                "ridge_manual", "ridge_48h_manual", "ridge_72h_manual"}
    require(names == {f"models/{name}.json" for name in required} |
            {"models/" + name for name in contract["binary_hashes_sha256"]}, "incomplete V2 manifest")
    for name, expected in contract["binary_hashes_sha256"].items():
        require(digest("models/" + name) == expected, f"V2 contract mismatch: {name}")


def channel():
    config = load("production/active.json")
    model = config["active_model"]
    require(config["automatic_promotion"] is False, "automatic promotion is disabled")
    fields = {"active_model", "automatic_promotion"}
    if model != "v2":
        require(model in CANDIDATES, "unrecognized production model")
        fields.add("transition_sha256")
        require(config["transition_sha256"] == digest(f"models/{model}/transition.json"),
                "transition approval does not match the selected package")
    require(set(config) == fields, "unexpected deployment settings")
    return model


def check_point_evidence(row, lead):
    # V2 has point forecasts at these leads, not a full predictive distribution.
    # Its MAE comparison is additional to the distribution tests in Release::load.
    keys = ("eligible", "paired", "weeks", "winning_weeks", "winning_cities")
    require(all(type(row[k]) is int for k in keys), f"{lead}h: invalid counts")
    require(row["eligible"] == row["paired"] and row["paired"] >= 14 and
            2 <= row["weeks"] <= row["paired"] and
            2 * row["weeks"] <= 3 * row["winning_weeks"] <= 3 * row["weeks"] and
            10 <= row["winning_cities"] <= 14, f"{lead}h: missing pairs or insufficient wins")
    keys = ("study_gain_percent", "negative_control_percent", "confirmation_gain_percent",
            "paired_lower_95_percent", "holm_p")
    require(all(type(row[k]) in (float, int) and math.isfinite(row[k]) for k in keys),
            f"{lead}h: invalid statistic")
    require(0.5 <= row["study_gain_percent"] <= 100 and row["negative_control_percent"] <= 0 and
            0 < row["paired_lower_95_percent"] <= row["confirmation_gain_percent"] <= 100 and
            0 <= row["holm_p"] <= 0.05, f"{lead}h: V2 comparison failed")


def transition(model):
    require(model in CANDIDATES, "unknown candidate")
    folder = Path("models") / model
    record = load(folder / "transition.json")
    review = load(folder / "review.json")
    require(record["candidate"] == model and record["review_sha256"] == digest(folder / "review.json"),
            "wrong channel or changed review")
    require(record["v2_manifest_sha256"] == digest(BASELINE), "comparison used a different V2 package")
    require(review["protocol_sha256"] == digest(folder / "protocol.md"), "protocol mismatch")
    require(review["reference_sha256"] != digest(BASELINE), "V2 cannot serve as a CRPS reference")
    require(record["same_targets_as_issued"] is True and record["block_days"] == 7 and
            record["cities"] == 14, "incompatible stations, times or blocks")
    require(re.fullmatch("[0-9a-f]{64}", record["planned_keys_sha256"]) and
            record["planned_keys_sha256"] == record["evaluated_keys_sha256"], "V2 keys changed")
    require(set(record["mae_vs_v2"]) == {"24", "48", "72"}, "expected all V2 lead times")
    for lead, row in record["mae_vs_v2"].items():
        check_point_evidence(row, lead)
    # Rust checks the reviewed bytes, model structure, MAE, CRPS, rain, embargo
    # and independent evidence. The flag exits before a network request or write.
    subprocess.run([ROOT / RUNTIME, "--candidate", model, "--validate-only"],
                   cwd=ROOT, stdout=sys.stderr, check=True)


def check(model, inventory=False):
    package = ROOT / "models" / model
    if inventory and not any((package / f).exists() or (package / f).is_symlink()
                             for f in ("transition.json", "review.json")):
        print(f"{model}: BLOCKED (no independent review submitted)")
        return
    transition(model)
    print(f"{model}: offline checks passed, deployment requires a separate approval")


def promotion(model, base):
    """A release submission and the PR selecting its exact bytes are separate reviews."""
    require(base and re.fullmatch("[a-f0-9]{40}", base), "expected the pull request base commit")
    if model == "v2":
        return  # Initial integration or rollback to the frozen V2 baseline.
    for name in PACKAGE:
        path = f"models/{model}/{name}"
        old = subprocess.check_output(["git", "show", f"{base}:{path}"], cwd=ROOT)
        require(old == read(path), f"submit {path} separately before selecting it")


def merged_change(paths):
    """Require the change on main to be the result of a GitHub PR merge."""
    commit = subprocess.check_output(
        ["git", "log", "--first-parent", "-1", "--format=%H", "--", *paths],
        cwd=ROOT, text=True).strip()
    require(re.fullmatch("[0-9a-f]{40}", commit), "missing deployment history")
    reviews = json.loads(subprocess.check_output(
        ["gh", "api", f"repos/SamoraDC/RustWeatherML/commits/{commit}/pulls"], cwd=ROOT))
    require(any(pr["merged_at"] and pr["base"]["ref"] == "main" and pr["merge_commit_sha"] == commit
                for pr in reviews), f"no merged main PR for {commit}")
    return commit


def authorize(model):
    # Only the successor production step has an API token. Never consult
    # GitHub for the existing V2 job, offline validation or PR checks.
    if model == "v2":
        return
    selected = merged_change(["production/active.json"])
    submitted = merged_change([f"models/{model}/{name}" for name in PACKAGE])
    require(selected != submitted, "selection and submission must be separate merges")
    subprocess.run(["git", "merge-base", "--is-ancestor", submitted, selected + "^1"],
                   cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["active", "inventory", "validate", "authorize", "promotion", *CANDIDATES])
    parser.add_argument("--base")
    args = parser.parse_args()
    verify_v2()
    active = channel()
    if args.command == "active":
        print(active)
    elif args.command == "promotion":
        promotion(active, args.base)
    elif args.command == "authorize":
        authorize(active)
    elif args.command == "validate":
        if active != "v2":
            transition(active)
        print(f"Verified production selection: {active}")
    elif args.command == "inventory":
        for model in CANDIDATES:
            check(model, inventory=model != active)
    else:
        check(args.command)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, TypeError, ValueError, OSError, OverflowError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Release blocked: {exc}")
