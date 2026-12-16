"""Regression controls for the CEG 3.4 review package, independent of the release ledger."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import ceg_reference as c

ROOT = Path(c.__file__).resolve().parent
FIXTURE = ROOT / "examples/minimal_valid_package.json"


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.p = json.loads(FIXTURE.read_text())
        self.bundle = c.load_ceg_package_from_json(self.p)
        self.g = self.bundle["graph"]
        self.atom = self.g.atoms["S1:O1"]

    def test_policy_and_external_digest(self):
        self.p.update(check_top_digests=False, pooled_numeral_policy="permit",
                      section_digests={"ledger_sha256": "0" * 64})
        result = c.verify_ceg_package_json(self.p)
        self.assertFalse(result["passed"])
        self.assertTrue(result["section_digests_checked"])
        self.assertEqual(result["pooled_numeral_policy"], "reject")
        record = result["claim_decisions"][0]
        self.assertEqual(record["promotion_decision"], "REJECT_INADMISSIBLE_OR_INVALID")
        self.assertIn("PACKAGE_REJECTED", record["violations"])
        self.assertTrue(c.verify_ceg_package_json(self.p, check_top_digests=False)["passed"])
        with self.assertRaises(c.CEGPackageSchemaError):
            c.verify_ceg_package_json(FIXTURE, expected_sha256="0" * 64)
        expected = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
        self.assertTrue(c.verify_ceg_package_json(FIXTURE, expected_sha256=expected)["external_file_digest_checked"])

    def test_identifier_roundtrip(self):
        ledger = json.loads((ROOT / "audit/BIBLIOGRAPHY-PRIMARY-LEDGER.json").read_text())
        tokens = ["DOI:" + x["doi"] + ":O1" for x in ledger["references"] if x.get("doi")]
        self.assertEqual(len(tokens), 51)
        for token in tokens + ["M1850:M1850_O19", "R1_0368:M1"]:
            self.assertEqual(c.TUPLE_RE.findall(f"In {token} evidence"), [token])
        self.assertTrue(c._is_identifier("VAR:R1_0394:A2_control_F(ab')2"))
        self.assertFalse(c.TUPLE_RE.fullmatch("S1:unknown"))

    def test_duplicate_registries(self):
        arms = self.p["studies"]["S1"]["variables"]
        for x in ([], ["A"], [arms[0]], [*arms, arms[0]]):
            with self.assertRaises(c.CEGPackageSchemaError):
                c.load_ceg_package_from_json(dict(self.p, study_variables={"S1": x}))
        self.p["atoms"][0]["raw_mentioned_arms"] = arms
        self.p["raw_mentioned_arms_by_tuple"] = {"S1:O1": list(reversed(arms))}
        self.assertTrue(c.verify_ceg_package_json(self.p)["passed"])
        self.p["raw_mentioned_arms_by_tuple"]["S1:O1"] = [arms[0]]
        with self.assertRaises(c.CEGPackageSchemaError):
            c.load_ceg_package_from_json(self.p)

    def test_negation_and_sign(self):
        for bad in ("- 12.4", "minus 12.4", "− 12.4", "-12.4"):
            q = deepcopy(self.p)
            # Author-time prose checks must not reject solely for stale metadata.
            q["claims"][0].pop("attestation_sha256")
            q["claims"][0]["prose_sentences"] = [f"In S1:O1 Drug X had {bad} ng/mL versus 24.8 ng/mL in placebo."]
            self.assertFalse(c.verify_ceg_package_json(q)["passed"], bad)
        for prefix in ("did not actually exceed ", "failed to remain above "):
            self.assertNotEqual(c.parse_prose_bound_operator(prefix), ">")
        self.assertEqual(c.parse_prose_bound_operator("exceeded "), ">")

    def test_bound_statistic(self):
        for stat, valid in (("P < 0.001", True), ("P > 0.001", False), ("p = 0.001", False),
                            ("P < 0.002", False), ("p < 1e-3", False)):
            q = deepcopy(self.p)
            # Author-time prose checks must not reject solely for stale metadata.
            q["claims"][0].pop("attestation_sha256")
            q["claims"][0]["prose_sentences"] = [f"In S1:O1 Drug X had 12.4 ng/mL versus 24.8 ng/mL in placebo ({stat})."]
            self.assertEqual(c.verify_ceg_package_json(q)["passed"], valid, stat)

    def test_unicode(self):
        for x in "ıɑɡɪʀꜱαа":
            self.assertTrue(c.contains_confusable_homoglyphs(f"hi{x}her"), x)
        for term in ("μM", "µg", "β-cell", "IL-1β", "TGF-β"):
            self.assertFalse(c.contains_confusable_homoglyphs(term), term)
        self.assertTrue(c.contains_forbidden_unicode("é\u0301"))

    def test_counterevidence_provenance(self):
        rec = replace(self.bundle["records"][0], polarity="CONTRADICTS", supporting_tuples=(),
                      counterevidence_tuples=("S1:O1",), typed_propositions=(),
                      requests_direct_quantitative_promotion=False)
        rec = c.populate_claim_attestation(rec, self.g.atoms, self.g.arm_aliases)
        self.assertTrue(self.g.verify_synthesis_record(rec).passed_all_invariants)
        bad = replace(self.atom, provenance=replace(self.atom.provenance, primary_pdf_verified=1))
        self.g.atoms["S1:O1"] = bad
        self.assertFalse(self.g.verify_synthesis_record(rec).passed_all_invariants)

    def test_approximation_and_ratio(self):
        a = replace(self.atom, focal_quantity=replace(self.atom.focal_quantity, relation="≈"))
        self.assertIn("≈ 12.4", c.render_atom_sentence(a))
        self.assertFalse(c.verify_prose_sentence(c.render_atom_sentence(a), {"S1:O1": a}))
        q = c.QuantitySpec("relative_change", "≈", "0.62", unit="ratio", change_direction="decrease")
        a = replace(a, focal_quantity=q, comparator_quantity=None, statistic_kind="odds_ratio",
                    p_value_or_interval="95% CI 0.53 to 0.72")
        text = c.render_atom_sentence(a)
        self.assertIn("odds ratio of ≈ 0.62", text)
        self.assertIn("95% CI 0.53 to 0.72", text)
        self.assertFalse(c.verify_prose_sentence(text, {"S1:O1": a}))

    def test_json_hygiene(self):
        with tempfile.TemporaryDirectory() as td:
            for raw, bad in ((b'{"x":1,"x":1}', True), (b'{"x":1.0}', True), (b'{"x":1}', False)):
                path = Path(td) / "test.json"
                path.write_bytes(raw)
                manifest = [{"path": path.name, "utf8_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}]
                result = c.verify_chunk_or_package_hygiene(td, manifest, byte_budget=1024)
                self.assertEqual(bool(result), bad, result)


if __name__ == "__main__":
    unittest.main()
