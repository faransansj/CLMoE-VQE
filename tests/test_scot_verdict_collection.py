import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.yonsei_dc1.scot_verdict_collection import collect_verdicts


def make_summary(protocol="nextqa-standard"):
    composition = protocol == "vqav2-composition"
    folds = ["G1", "G2", "G3", "G4", "G5"] if composition else [None]
    subsets = ("all", "novel", "seen") if composition else ("all",)
    summary = {
        "kind": "SCoT-protocol-summary",
        "schema_version": 1,
        "ok": True,
        "errors": [],
        "protocol": protocol,
        "scope": "full",
        "experiment": "full",
        "smoke_gate": False,
        "full_protocol_claim": True,
        "original_paper_reproduction": False,
        "complete_five_folds_per_variant": composition,
        "runs": [],
        "variants": {},
    }
    for variant, offset in (("public", 2), ("paper", 0)):
        runs = []
        for index, fold in enumerate(folds):
            run_path = f"/remote/runs/{protocol}-{variant}-{fold or 'standard'}"
            runs.append({
                "run": run_path,
                "reload": run_path + "-reload",
                "dataset": "vqav2" if composition else "nextqa",
                "protocol": protocol,
                "variant": variant,
                "fold": fold,
                "scope": "full",
                "experiment": "full",
                "precision": "bf16",
                "readiness_sha256": "a" * 64,
                "training_provenance_sha256": "b" * 64,
                "diagnosis_sha256": "c" * 64,
                "initial_state_sha256": "d" * 64,
                "checkpoint_sha256": "e" * 64,
                "reload_score_agreement": True,
                "metrics": {
                    subset: {"AP": 40.0 + index + offset,
                             "AF": 3.0 + index + offset,
                             "BWT": -1.0 + index + offset}
                    for subset in subsets
                },
                "amp": {
                    "attempts": 12,
                    "applied": 10,
                    "skipped": 2,
                    "scaler_instances": 1,
                    "bf16_context_calls": 12,
                    "all_applied_gradients_finite": True,
                },
            })
        summary["runs"].extend(runs)
        summary["variants"][variant] = {
            "folds": list(folds),
            "fold_mean_metrics": {
                subset: {
                    metric: sum(run["metrics"][subset][metric] for run in runs) / len(runs)
                    for metric in ("AP", "AF", "BWT")
                }
                for subset in subsets
            },
            "amp_totals": {
                key: sum(run["amp"][key] for run in runs)
                for key in ("attempts", "applied", "skipped", "bf16_context_calls")
            },
            "runs": copy.deepcopy(runs),
        }
    return summary


def make_verdict(summary):
    return {
        "job_id": "12345",
        "path": "/remote/verdicts/summary-12345.json",
        "protocol": summary["protocol"],
        "experiment": summary["experiment"],
        "runs": [
            {key: run[key] for key in ("run", "variant", "fold")}
            for run in summary["runs"]
        ],
    }


class ScotVerdictCollectionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        self.summary = make_summary()
        self.verdict = make_verdict(self.summary)

    def collect(self, summary, verdict=None, output=None):
        verdict = self.verdict if verdict is None else verdict
        raw = json.dumps(summary, indent=2) + "\n"
        payload = {"job_id": verdict["job_id"], "state": "NOT_IN_QUEUE", "summary": raw}
        results = collect_verdicts([verdict], [payload], self.output if output is None else output)
        self.assertEqual(len(results), 1)
        return results[0], raw

    def assert_uncovered(self, result, status):
        self.assertEqual(result["status"], status)
        self.assertFalse(result.get("covered_runs"))

    def test_valid_full_pairs_are_collected_with_metrics_and_amp_counts(self):
        for protocol in ("nextqa-standard", "vqav2-composition"):
            with self.subTest(protocol=protocol):
                summary = make_summary(protocol)
                verdict = make_verdict(summary)
                output = self.output / protocol
                result, raw = self.collect(summary, verdict, output)
                self.assertEqual(result["status"], "passed")
                self.assertEqual(result["job_id"], verdict["job_id"])
                self.assertEqual(result["errors"], [])
                self.assertCountEqual(result["covered_runs"], [run["run"] for run in verdict["runs"]])
                self.assertEqual(result["summary_sha256"], hashlib.sha256(raw.encode()).hexdigest())
                self.assertEqual((output / "collected" / "12345.json").read_bytes(), raw.encode())
                for variant in ("public", "paper"):
                    for key in ("folds", "fold_mean_metrics", "amp_totals"):
                        self.assertEqual(result["variants"][variant][key], summary["variants"][variant][key])
                self.assertEqual(
                    result["public_minus_paper"],
                    {subset: {metric: 2.0 for metric in ("AP", "AF", "BWT")}
                     for subset in summary["variants"]["public"]["fold_mean_metrics"]},
                )
                analysis = json.loads((output / "analysis.json").read_text())
                self.assertEqual(analysis["results"], [result])

    def test_missing_composition_fold_is_invalid(self):
        for manifest_also_missing_fold in (False, True):
            with self.subTest(manifest_also_missing_fold=manifest_also_missing_fold):
                summary = make_summary("vqav2-composition")
                verdict = make_verdict(summary)
                removed = summary["runs"].pop()
                paper = summary["variants"]["paper"]
                paper["runs"].pop()
                paper["folds"].pop()
                for subset, metrics in paper["fold_mean_metrics"].items():
                    for metric in metrics:
                        metrics[metric] = sum(run["metrics"][subset][metric] for run in paper["runs"]) / len(paper["runs"])
                for key in paper["amp_totals"]:
                    paper["amp_totals"][key] = sum(run["amp"][key] for run in paper["runs"])
                if manifest_also_missing_fold:
                    verdict["runs"] = [run for run in verdict["runs"] if run["run"] != removed["run"]]
                result, _ = self.collect(summary, verdict, self.output / str(manifest_also_missing_fold))
                self.assert_uncovered(result, "invalid")
                self.assertTrue(result["errors"])

    def test_wrong_run_identity_is_invalid(self):
        for field, wrong_value in (("run", "/remote/runs/unrelated"), ("variant", "paper"), ("fold", "G1")):
            with self.subTest(field=field):
                summary = copy.deepcopy(self.summary)
                summary["runs"][0][field] = wrong_value
                summary["variants"]["public"]["runs"][0][field] = wrong_value
                result, _ = self.collect(summary, output=self.output / field)
                self.assert_uncovered(result, "invalid")
                self.assertTrue(result["errors"])

    def test_failed_summary_without_top_level_protocol_is_failed(self):
        summary = {
            "kind": "SCoT-protocol-summary",
            "schema_version": 1,
            "ok": False,
            "errors": [{"run": self.verdict["runs"][0]["run"], "type": "RuntimeError",
                        "message": "Authenticated native training did not complete successfully"}],
            "runs": [],
        }
        result, _ = self.collect(summary)
        self.assert_uncovered(result, "failed")
        self.assertTrue(result["errors"])

    def test_no_summary_distinguishes_pending_from_awaiting_verdict(self):
        cases = ((None, "pending"), ("PENDING", "pending"), ("CONFIGURING", "pending"),
                 ("RUNNING", "running"), ("NOT_IN_QUEUE", "awaiting_verdict"))
        for state, expected in cases:
            with self.subTest(state=state):
                payloads = [] if state is None else [{"job_id": "12345", "state": state}]
                output = self.output / str(state)
                results = collect_verdicts([self.verdict], payloads, output)
                self.assertEqual(len(results), 1)
                self.assert_uncovered(results[0], expected)
                self.assertFalse((output / "collected" / "12345.json").exists())
                self.assertEqual(json.loads((output / "analysis.json").read_text())["results"], results)

    def test_cached_completion_survives_later_missing_payload(self):
        first, raw = self.collect(self.summary)
        self.assertEqual(first["status"], "passed")
        results = collect_verdicts([self.verdict], [], self.output)
        self.assertEqual(len(results), 1)
        cached = results[0]
        self.assertEqual(cached["status"], "passed")
        for key in ("covered_runs", "summary_sha256", "variants", "public_minus_paper"):
            self.assertEqual(cached[key], first[key])
        self.assertEqual((self.output / "collected" / "12345.json").read_bytes(), raw.encode())
        self.assertEqual(json.loads((self.output / "analysis.json").read_text())["results"], results)

    def test_cached_completion_is_revalidated_against_manifest(self):
        first, _ = self.collect(self.summary)
        self.assertEqual(first["status"], "passed")
        changed_verdict = copy.deepcopy(self.verdict)
        changed_verdict["runs"][0]["run"] = "/remote/runs/replacement"
        results = collect_verdicts([changed_verdict], [], self.output)
        self.assertEqual(len(results), 1)
        self.assert_uncovered(results[0], "invalid")
        self.assertTrue(results[0]["errors"])

    def test_nonfinite_metrics_are_invalid(self):
        for metric in ("AP", "AF", "BWT"):
            for value in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(metric=metric, value=value):
                    summary = copy.deepcopy(self.summary)
                    summary["runs"][0]["metrics"]["all"][metric] = value
                    public = summary["variants"]["public"]
                    public["runs"][0]["metrics"]["all"][metric] = value
                    public["fold_mean_metrics"]["all"][metric] = value
                    result, _ = self.collect(summary, output=self.output / f"{metric}-{value}")
                    self.assert_uncovered(result, "invalid")
                    self.assertTrue(result["errors"])


if __name__ == "__main__":
    unittest.main()
