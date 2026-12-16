"""NEON NEW-V37-01. Test the ordered prose commitment under an external lock."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest

import ceg_reference as c
import domain_vignettes as d


ROOT = Path(c.__file__).resolve().parent
FIXTURE = ROOT / "examples/minimal_valid_package.json"


def lock(raw):
    pkg = c.load_ceg_package_from_json(raw)
    return c.compute_ceg_section_digests(pkg["graph"], pkg["initial_corpus"], pkg["settled_corpus"],
                                         pkg["patch_events"], pkg["records"])


def reissue(raw):
    pkg = c.load_ceg_package_from_json(raw)
    g = pkg["graph"]
    raw["claims"][0]["attestation_sha256"] = c.compute_claim_attestation_sha256(
        pkg["records"][0], g.atoms, g.arm_aliases)


class ProseBinding(unittest.TestCase):
    def setUp(self):
        self.raw = json.loads(FIXTURE.read_text())
        self.raw["section_digests"] = lock(self.raw)

    def check_paths(self, raw, error=None):
        """Supply the untouched six-section manifest, even if the input file hash is fresh."""
        desired = error is None
        self.assertEqual(len(raw["section_digests"]), 6)
        api = c.verify_ceg_package(**c.load_ceg_package_from_json(raw))
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "package.json"
            f.write_text(json.dumps(raw, sort_keys=True))
            json_report = c.verify_ceg_package_json(f, expected_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
            flags = ["-O", "-B"] if sys.flags.optimize else ["-B"]
            process = subprocess.run([sys.executable, *flags, str(ROOT / "ceg_reference.py"), "verify", str(f)],
                                     capture_output=True, text=True)
            self.assertEqual(process.returncode, int(not desired), process.stderr)
            cli_report = json.loads(process.stdout)
        self.assertTrue(json_report["external_file_digest_checked"])
        for report in (api, json_report, cli_report):
            self.assertTrue(report["section_digests_checked"])
            self.assertEqual(report["passed"], desired, report["violations"])
            if error:
                self.assertIn(error, str(report["violations"]))
        expected = "PROMOTE_QUANTITATIVE_PARAMETER" if desired else "REJECT_INADMISSIBLE_OR_INVALID"
        self.assertEqual(api["record_reports"][0].promotion_decision, expected)
        for report in (json_report, cli_report):
            self.assertEqual(report["claim_decisions"][0]["promotion_decision"], expected)

    def test_attested_fixture_and_attacks(self):
        self.check_paths(self.raw)
        for prose in ([], ["completely cured every patient and eliminated all mortality"]):
            with self.subTest(prose=prose):
                raw = deepcopy(self.raw)
                raw["claims"][0]["prose_sentences"] = prose
                self.check_paths(raw, "I6_STALE_CLAIM_ATTESTATION")
                raw["claims"][0].pop("attestation_sha256")
                self.check_paths(raw, "I6_MISSING_CLAIM_ATTESTATION")
                reissue(raw)
                self.check_paths(raw, "DIGEST_LOCK_MISMATCH (records_non_prose_sha256)")

    def test_legacy_unattested_manifest(self):
        # A legacy lock calculated before any attestation existed must fail even when hashes match.
        self.raw["claims"][0].pop("attestation_sha256")
        self.raw["section_digests"] = lock(self.raw)
        for prose in ([], ["completely cured every patient and eliminated all mortality"]):
            self.raw["claims"][0]["prose_sentences"] = prose
            self.raw["check_top_digests"] = False
            self.assertEqual(lock(self.raw), self.raw["section_digests"])
            self.check_paths(self.raw, "I6_MISSING_CLAIM_ATTESTATION")

    def test_unlocked_modes_are_explicit(self):
        self.raw["claims"][0]["attestation_sha256"] = None
        self.raw["section_digests"] = lock(self.raw)
        locked = c.verify_ceg_package_json(self.raw)
        self.assertIn("I6_MISSING_CLAIM_ATTESTATION", str(locked["violations"]))
        weak = c.verify_ceg_package_json(self.raw, check_top_digests=False)
        self.raw.pop("section_digests")
        unlocked = c.verify_ceg_package_json(self.raw)
        for report in (weak, unlocked):
            self.assertTrue(report["passed"])
            self.assertFalse(report["section_digests_checked"])

    def test_vignettes_and_partial_coverage(self):
        for builder in (d.build_drug_development_vignette, d.build_sport_exercise_vignette, d.build_t1d_vignette):
            b = builder()
            args = b.graph, b.initial_corpus, b.settled_corpus, b.patch_events
            records = list(b.valid_records)
            envelopes = [c.record_to_envelope(r) for r in records]
            pins = c.compute_ceg_section_digests(*args, records, record_envelopes=envelopes)
            ok = c.verify_ceg_package(*args, records, section_digests=pins, record_envelopes=envelopes)
            self.assertTrue(ok["passed"], ok["violations"])
            records[-1] = replace(records[-1], attestation_sha256=None)
            envelopes[-1] = c.record_to_envelope(records[-1])
            fresh = c.compute_ceg_section_digests(*args, records, record_envelopes=envelopes)
            bad = c.verify_ceg_package(*args, records, section_digests=fresh, record_envelopes=envelopes)
            self.assertIn("I6_MISSING_CLAIM_ATTESTATION", str(bad["violations"]))
            self.assertTrue(all(r.promotion_decision == "REJECT_INADMISSIBLE_OR_INVALID"
                                for r in bad["record_reports"]))

