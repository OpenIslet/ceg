#!/usr/bin/env python3
"""Standard-library unit tests for the standalone CEG JSON package loader and CLI verifier."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import ceg_reference as ceg  # noqa: E402

CLI_SCRIPT = REPO_ROOT / "ceg_reference.py"
VALID_FIXTURE = REPO_ROOT / "examples" / "minimal_valid_package.json"
INVALID_FIXTURE = REPO_ROOT / "examples" / "minimal_invalid_package.json"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONWARNINGS"] = "error"
    return subprocess.run(
        [sys.executable, "-B", str(CLI_SCRIPT), *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class TestCEGCliJsonVerifier(unittest.TestCase):
    def test_help_exits_zero(self) -> None:
        for argv in (("--help",), ("-h",), ("verify", "--help")):
            with self.subTest(argv=argv):
                proc = _run_cli(*argv)
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertIn("ceg_reference.py verify", proc.stdout)
                self.assertIn("Exit codes:", proc.stdout)

    def test_valid_fixture_verify_subcommand_and_shorthand(self) -> None:
        proc_verify = _run_cli("verify", str(VALID_FIXTURE))
        self.assertEqual(proc_verify.returncode, 0, msg=proc_verify.stderr)
        self.assertEqual(proc_verify.stderr, "")
        decision = json.loads(proc_verify.stdout)

        self.assertTrue(decision["passed"])
        self.assertEqual(decision["violation_count"], 0)
        self.assertEqual(decision["violations"], [])
        self.assertEqual(decision["studies_verified"], 1)
        self.assertEqual(decision["atoms_verified"], 1)
        self.assertEqual(decision["records_verified"], 1)
        self.assertEqual(len(decision["graph_digest"]), 64)
        self.assertEqual(len(decision["claim_decisions"]), 1)
        claim = decision["claim_decisions"][0]
        self.assertEqual(claim["record_id"], "C1_DIRECT_CLINICAL")
        self.assertTrue(claim["passed_all_invariants"])
        self.assertEqual(claim["promotion_decision"], "PROMOTE_QUANTITATIVE_PARAMETER")
        self.assertEqual(claim["transfer_classes"], {"S1:O1": "DIRECT_MATCH"})
        self.assertEqual(claim["unresolved_axes"], [])

        # Positional shorthand produces an identical decision and graph digest.
        proc_short = _run_cli(str(VALID_FIXTURE), "--compact")
        self.assertEqual(proc_short.returncode, 0, msg=proc_short.stderr)
        self.assertEqual(json.loads(proc_short.stdout), decision)

    def test_invalid_fixture_fails_with_exit_1_and_violation_code(self) -> None:
        proc = _run_cli("verify", str(INVALID_FIXTURE))
        self.assertEqual(proc.returncode, 1, msg=proc.stderr)
        self.assertEqual(proc.stderr, "")
        decision = json.loads(proc.stdout)

        self.assertFalse(decision["passed"])
        self.assertGreaterEqual(decision["violation_count"], 1)
        self.assertTrue(
            any("I4_INADMISSIBLE_CONTEXT_TRANSFER" in v for v in decision["violations"]),
            msg=decision["violations"],
        )
        self.assertEqual(len(decision["graph_digest"]), 64)
        self.assertEqual(len(decision["claim_decisions"]), 1)
        claim = decision["claim_decisions"][0]
        self.assertFalse(claim["passed_all_invariants"])
        self.assertEqual(claim["promotion_decision"], "REJECT_INADMISSIBLE_OR_INVALID")
        self.assertEqual(claim["transfer_classes"], {"S1:O1": "INADMISSIBLE_TRANSFER"})
        self.assertEqual(claim["unresolved_axes"], ["system"])

    def test_malformed_json_and_invalid_schemas_exit_2(self) -> None:
        base = json.loads(VALID_FIXTURE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 1. Broken JSON syntax
            broken = tmp_dir / "broken.json"
            broken.write_text('{"lattice": ', encoding="utf-8")
            proc = _run_cli("verify", str(broken))
            self.assertEqual(proc.returncode, 2)
            self.assertEqual(proc.stdout, "")
            self.assertIn("CEG_PACKAGE_SCHEMA_ERROR", proc.stderr)

            # 2. Missing required top-level key
            missing_lattice = copy.deepcopy(base)
            del missing_lattice["lattice"]
            p_missing = tmp_dir / "missing_lattice.json"
            p_missing.write_text(json.dumps(missing_lattice), encoding="utf-8")
            proc = _run_cli("verify", str(p_missing))
            self.assertEqual(proc.returncode, 2)
            self.assertIn("lattice", proc.stderr)

            # 3. Unknown top-level key (e.g. typo 'claim' instead of 'claims')
            typo = copy.deepcopy(base)
            typo["claim"] = typo.pop("claims")
            p_typo = tmp_dir / "typo.json"
            p_typo.write_text(json.dumps(typo), encoding="utf-8")
            proc = _run_cli("verify", str(p_typo))
            self.assertEqual(proc.returncode, 2)
            self.assertIn("unknown key", proc.stderr)

            # 4. Raw JSON float violates RFC 8785 float-free contract
            with_float = tmp_dir / "with_float.json"
            with_float.write_text(
                VALID_FIXTURE.read_text(encoding="utf-8").replace('"12.4"', "12.4", 1),
                encoding="utf-8",
            )
            proc = _run_cli("verify", str(with_float))
            self.assertEqual(proc.returncode, 2)
            self.assertIn("float", proc.stderr.lower())

            # 5. Duplicate JSON keys rejected
            dup = tmp_dir / "dup_key.json"
            dup.write_text('{"corpus_id": "a", "corpus_id": "b"}', encoding="utf-8")
            proc = _run_cli("verify", str(dup))
            self.assertEqual(proc.returncode, 2)
            self.assertIn("CANONICAL_JSON_DUPLICATE_KEY", proc.stderr)

            # 6. Non-object JSON root
            arr = tmp_dir / "array_root.json"
            arr.write_text("[]", encoding="utf-8")
            proc = _run_cli(str(arr))
            self.assertEqual(proc.returncode, 2)
            self.assertIn("expected JSON object", proc.stderr)

            # 7. Missing file
            proc = _run_cli("verify", str(tmp_dir / "does_not_exist.json"))
            self.assertEqual(proc.returncode, 2)
            self.assertIn("CEG_PACKAGE_SCHEMA_ERROR", proc.stderr)

    def test_no_args_exits_2(self) -> None:
        proc = _run_cli()
        self.assertEqual(proc.returncode, 2)
        self.assertIn("usage:", proc.stderr)

    def test_bounded_bridge_with_prospective_gate_and_nested_graph_form(self) -> None:
        base = json.loads(VALID_FIXTURE.read_text(encoding="utf-8"))
        # Move study & atom to human_primary_dish (above bridge_floor, below human_clinical)
        nested = {
            "corpus_id": "bridge_demo",
            "graph": {
                "lattice": base["lattice"],
                "studies": {"S1": {"system": "human_primary_dish"}},
                "study_variables": {"S1": ["VAR:S1:drug_x", "VAR:S1:placebo"]},
                "arm_aliases": {
                    "VAR:S1:drug_x": ["Drug X"],
                    "VAR:S1:placebo": ["placebo"],
                },
                "atoms": {
                    "S1:O1": dict(
                        base["atoms"][0],
                        context={"system": "human_primary_dish"},
                    )
                },
            },
            "records": [
                dict(
                    base["claims"][0],
                    record_id="C1_BRIDGE",
                    polarity="CANDIDATE_UPGRADE",
                    requests_direct_quantitative_promotion=False,
                    prospective_gate={
                        "gate_id": "G1_CLINICAL_TRIAL",
                        "unresolved_context_axes": ["system"],
                        "head_to_head_arms": ["Drug X", "placebo"],
                        "primary_readout_and_unit": "Serum biomarker concentration (ng/mL)",
                        "quantitative_pass_threshold": ">= 30% reduction vs placebo at 12 weeks",
                    },
                )
            ],
        }
        decision = ceg.verify_ceg_package_json(nested)
        self.assertTrue(decision["passed"], msg=decision["violations"])
        self.assertEqual(decision["claim_decisions"][0]["promotion_decision"], "HOLD_FOR_PROSPECTIVE_FALSIFIER")
        self.assertEqual(decision["claim_decisions"][0]["transfer_classes"], {"S1:O1": "BOUNDED_BRIDGE"})
        self.assertEqual(decision["claim_decisions"][0]["unresolved_axes"], ["system"])

    def test_patch_events_and_section_digests_and_structure_only_flag(self) -> None:
        base = json.loads(VALID_FIXTURE.read_text(encoding="utf-8"))
        loaded = ceg.load_ceg_package_from_json(base)
        settled = copy.deepcopy(loaded["settled_corpus"])
        initial = copy.deepcopy(settled)
        # Simulate a reversible curation fix to sample_size: 118 -> 120
        initial["studies"][0]["outcomes"][0]["sample_size"] = 118
        before_sha = ceg.sha256_canonical(initial["studies"][0])
        after_sha = ceg.sha256_canonical(settled["studies"][0])

        patch_event = {
            "event_id": "E001",
            "study_id": "S1",
            "json_pointer": "/studies/0/outcomes/0/sample_size",
            "old_value": 118,
            "new_value": 120,
            "rationale": "Verified total randomized n=120 from Table 2.",
            "study_sha256_before": before_sha,
            "study_sha256_after": after_sha,
        }
        pkg_with_patch = copy.deepcopy(base)
        pkg_with_patch["initial_corpus"] = initial
        pkg_with_patch["settled_corpus"] = settled
        pkg_with_patch["patch_events"] = [patch_event]

        loaded2 = ceg.load_ceg_package_from_json(pkg_with_patch)
        digests = ceg.compute_ceg_section_digests(
            loaded2["graph"],
            loaded2["initial_corpus"],
            loaded2["settled_corpus"],
            loaded2["patch_events"],
            loaded2["records"],
        )
        pkg_with_patch["section_digests"] = digests

        with tempfile.TemporaryDirectory() as tmp:
            ok_path = Path(tmp) / "patched_ok.json"
            ok_path.write_text(json.dumps(pkg_with_patch), encoding="utf-8")
            proc_ok = _run_cli("verify", str(ok_path))
            self.assertEqual(proc_ok.returncode, 0, msg=proc_ok.stdout + proc_ok.stderr)
            dec_ok = json.loads(proc_ok.stdout)
            self.assertTrue(dec_ok["passed"])
            self.assertTrue(dec_ok["section_digests_checked"])
            self.assertEqual(dec_ok["events_verified"], 1)

            # Corrupt a digest lock -> Layer-2 fails (exit 1), Layer-1 --structure-only passes (exit 0)
            tampered = copy.deepcopy(pkg_with_patch)
            tampered["section_digests"]["atoms_sha256"] = "0" * 64
            bad_path = Path(tmp) / "patched_bad_digest.json"
            bad_path.write_text(json.dumps(tampered), encoding="utf-8")

            proc_bad = _run_cli("verify", str(bad_path))
            self.assertEqual(proc_bad.returncode, 1)
            dec_bad = json.loads(proc_bad.stdout)
            self.assertFalse(dec_bad["passed"])
            self.assertTrue(any("DIGEST_LOCK_MISMATCH" in v for v in dec_bad["violations"]))

            proc_l1 = _run_cli("verify", str(bad_path), "--structure-only")
            self.assertEqual(proc_l1.returncode, 0, msg=proc_l1.stdout + proc_l1.stderr)
            dec_l1 = json.loads(proc_l1.stdout)
            self.assertTrue(dec_l1["passed"])
            self.assertFalse(dec_l1["check_top_digests"])
            self.assertFalse(dec_l1["section_digests_checked"])

    def test_stale_claim_attestation_rejected(self) -> None:
        base = json.loads(VALID_FIXTURE.read_text(encoding="utf-8"))
        base["claims"][0]["attestation_sha256"] = "0" * 64
        decision = ceg.verify_ceg_package_json(base)
        self.assertFalse(decision["passed"])
        self.assertTrue(
            any("I6_STALE_CLAIM_ATTESTATION" in v for v in decision["violations"]),
            msg=decision["violations"],
        )


if __name__ == "__main__":
    unittest.main()
