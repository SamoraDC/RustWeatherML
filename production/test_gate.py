"""Adversarial checks for the release selector. All candidate data are synthetic."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate


class ReleaseChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        override = patch.object(gate, "ROOT", self.root)
        override.start()
        self.addCleanup(override.stop)
        (self.root / "production").mkdir()
        (self.root / gate.BASELINE).write_bytes(b"synthetic baseline")
        self.select("v2")

    def write(self, path, obj):
        (self.root / path).write_text(json.dumps(obj))

    def select(self, name, **opts):
        self.write("production/active.json", dict(active_model=name, automatic_promotion=False, **opts))

    def submit(self, name):
        folder = Path("models") / name
        (self.root / folder).mkdir(parents=True)
        (self.root / folder / "protocol.md").write_bytes(b"locked protocol")
        self.write(folder / "review.json", {
            "protocol_sha256": gate.digest(folder / "protocol.md"),
            "reference_sha256": "b" * 64,
        })
        point = dict(eligible=140, paired=140, weeks=10, winning_weeks=7, winning_cities=10,
                     study_gain_percent=0.5, negative_control_percent=0.0,
                     confirmation_gain_percent=0.3, paired_lower_95_percent=0.01, holm_p=0.05)
        record = dict(candidate=name, review_sha256=gate.digest(folder / "review.json"),
                      v2_manifest_sha256=gate.digest(gate.BASELINE), same_targets_as_issued=True,
                      cities=14, block_days=7, planned_keys_sha256="a"*64, evaluated_keys_sha256="a"*64,
                      mae_vs_v2={lead: point.copy() for lead in ("24", "48", "72")})
        self.write(folder / "transition.json", record)
        return record

    def test_selector_rejects_automatic_or_unknown_targets(self):
        self.assertEqual(gate.channel(), "v2")
        for name in ["latest", "../v2", "v3", "v4"]:
            self.select(name)
            with self.assertRaises((KeyError, ValueError)):
                gate.channel()
        self.write("production/active.json", dict(active_model="v2", automatic_promotion=True))
        with self.assertRaises(ValueError):
            gate.channel()
        (self.root / "production/active.json").write_text(
            '{"active_model":"v4","active_model":"v2","automatic_promotion":false}')
        with self.assertRaises(ValueError):
            gate.channel()

    def test_both_channels_require_native_validation_and_separate_selection(self):
        for name in gate.CANDIDATES:
            self.submit(name)
            with patch.object(gate.subprocess, "run") as run:
                gate.transition(name)
                run.assert_called_once_with([self.root / gate.RUNTIME, "--candidate", name, "--validate-only"],
                                            cwd=self.root, stdout=sys.stderr, check=True)
            self.assertEqual(gate.channel(), "v2")
            self.select(name, transition_sha256=gate.digest(f"models/{name}/transition.json"))
            self.assertEqual(gate.channel(), name)
            self.write(f"models/{name}/transition.json", {})
            with self.assertRaises(ValueError):
                gate.channel()
            self.select("v2")

    def test_no_review_or_partial_submission_cannot_pass(self):
        with self.assertRaises(ValueError):
            gate.check("v4")
        self.submit("v3")
        (self.root / "models/v3/transition.json").unlink()
        with self.assertRaises(ValueError):
            gate.check("v3", inventory=True)

    def test_mismatched_reference_protocol_comparison_and_review(self):
        record = self.submit("v3")
        for field, value in dict(candidate="v4", review_sha256="a"*64, v2_manifest_sha256="e"*64,
                                 cities=13, block_days=1, same_targets_as_issued=False,
                                 evaluated_keys_sha256="1"*64, mae_vs_v2={}).items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.write("models/v3/transition.json", dict(record, **{field: value}))
                gate.transition("v3")
        self.write("models/v3/transition.json", record)
        (self.root / "models/v3/protocol.md").write_bytes(b"edited after data")
        with self.assertRaises(ValueError):
            gate.transition("v3")

    def test_scientific_rejections_on_each_point_horizon(self):
        record = self.submit("v4")
        for lead, good in record["mae_vs_v2"].items():
            for field, value in dict(paired=139, weeks=1, winning_cities=9, winning_weeks=6,
                                     study_gain_percent=0.499, negative_control_percent=0.001,
                                     paired_lower_95_percent=0, confirmation_gain_percent=float("nan"),
                                     holm_p=0.050001, eligible=True).items():
                with self.subTest(field=field, lead=lead), self.assertRaises(ValueError):
                    gate.check_point_evidence(dict(good, **{field: value}), lead)

    def test_promotion_requires_previous_submission(self):
        self.submit("v4")
        with patch.object(gate.subprocess, "check_output", return_value=b"previous review"):
            with self.assertRaises(ValueError):
                gate.promotion("v4", "1"*40)
        gate.promotion("v2", "1"*40)

    def test_native_failure_is_a_veto(self):
        self.submit("v4")
        with patch.object(gate.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "validation")):
            with self.assertRaises(subprocess.CalledProcessError):
                gate.transition("v4")

    def test_v2_requires_no_network_or_approval_lookup(self):
        with patch.object(gate, "merged_change") as lookup:
            gate.authorize("v2")
            lookup.assert_not_called()

    def test_reject_direct_push_and_combined_submission(self):
        with patch.object(gate.subprocess, "check_output", side_effect=["a"*40, b"[]"]):
            with self.assertRaises(ValueError):
                gate.authorize("v3")
        with patch.object(gate, "merged_change", return_value="b"*40):
            with self.assertRaises(ValueError):
                gate.authorize("v4")

    def test_distinct_merged_pull_requests_in_order(self):
        def merged(sha):
            return json.dumps([dict(merged_at="2026-12-29", base=dict(ref="main"), merge_commit_sha=sha)])
        replies = ["a"*40, merged("a"*40), "b"*40, merged("b"*40)]
        with patch.object(gate.subprocess, "check_output", side_effect=replies), patch.object(gate.subprocess, "run") as run:
            gate.authorize("v4")
            run.assert_called_once_with(["git", "merge-base", "--is-ancestor", "b"*40, "a"*40+"^1"],
                                        cwd=self.root, check=True)

    def test_no_symlink_substitution(self):
        (self.root / "production/alias").symlink_to("active.json")
        with self.assertRaises(ValueError):
            gate.read("production/alias")


if __name__ == "__main__":
    unittest.main()
