"""Bounded Unicode, signed-value, scale, label and gate checks with fresh locks."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unicodedata
import unittest

import ceg_reference as c

ROOT = Path(c.__file__).resolve().parent
SOURCE = ROOT / "examples/minimal_valid_package.json"


class Numeric38(unittest.TestCase):
    def setUp(self):
        self.pkg = c.load_ceg_package_from_json(SOURCE)
        self.g = self.pkg["graph"]
        self.base = self.g.atoms["S1:O1"]

    def check(self, expected, atom, text=None):
        g = replace(self.g, atoms={atom.outcome_tuple: atom})
        rec = replace(self.pkg["records"][0],
                      prose_sentences=(text,) if text else (),
                      typed_propositions=(c.proposition_from_atom(atom, "P"),))
        signed = c.populate_claim_attestation(rec, g.atoms, g.arm_aliases)
        corpus = c.settled_corpus_from_graph(g, "numeric38")
        args = g, corpus, corpus, (), (signed,)
        result = c.verify_ceg_package(*args, section_digests=c.compute_ceg_section_digests(*args))
        self.assertTrue(result["section_digests_checked"])
        self.assertEqual(result["passed"], expected, (text, result["violations"]))
        expected_decision = ("PROMOTE_QUANTITATIVE_PARAMETER" if expected
                             else "REJECT_INADMISSIBLE_OR_INVALID")
        self.assertEqual(result["record_reports"][0].promotion_decision, expected_decision)

    def test_math_repertoire(self):
        allowed = "+=<>~≤≥≈×±−÷|"
        self.assertFalse(c.contains_forbidden_unicode(allowed))
        for ch in map(chr, range(0x2200, 0x2B00)):
            if unicodedata.category(ch) == "Sm" and ch not in allowed:
                self.assertTrue(c.contains_forbidden_unicode(ch), repr(ch))
        for ch in "﹣⁻₋－∓":
            self.assertTrue(c.contains_forbidden_unicode(ch), repr(ch))

    def test_operator_cli(self):
        # Mutate the displayed relation and issue new attestations and locks.
        # Stale hashes cannot account for the refusal.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "claim.json"
            for op, target in [(ch, "x") for ch in "=≨≩≆⩽≦"] + [(ch, "p") for ch in "<≫⩾≧"]:
                with self.subTest(op=op):
                    val = op if target == "x" else ""
                    prob = op if target == "p" else "<"
                    text = (f"In S1:O1 Drug X showed {val} 12.4 ng/mL versus 24.8 ng/mL "
                            f"in placebo (p {prob} 0.001, n = 120).")
                    ok = op in "=<"
                    self.assertEqual(not c.verify_prose_sentence(text, self.g.atoms, self.g.arm_aliases), ok)
                    raw = json.loads(SOURCE.read_text(encoding="utf-8"))
                    rec = replace(self.pkg["records"][0], prose_sentences=(text,))
                    rec = c.populate_claim_attestation(rec, self.g.atoms, self.g.arm_aliases)
                    raw["claims"][0].update(prose_sentences=[text], attestation_sha256=rec.attestation_sha256)
                    raw["section_digests"] = c.compute_ceg_section_digests(
                        self.g, self.pkg["initial_corpus"], self.pkg["settled_corpus"],
                        self.pkg["patch_events"], [rec])
                    result = c.verify_ceg_package_json(raw)
                    self.assertTrue(result["section_digests_checked"])
                    self.assertEqual(result["passed"], ok, result["violations"])
                    if not ok:
                        self.assertIn("I3_TOK_FORBIDDEN_UNICODE", str(result["violations"]))
                    path.write_text(json.dumps(raw), encoding="utf-8")
                    flags = ["-O"] if sys.flags.optimize else []
                    cmd = [sys.executable, *flags, "-B", str(ROOT / "ceg_reference.py"), "verify", str(path)]
                    run = subprocess.run(cmd, capture_output=True, text=True)
                    self.assertEqual(run.returncode, 0 if ok else 1, run.stderr)
                    self.assertEqual(json.loads(run.stdout)["passed"], ok)

    def test_signs(self):
        q = c.QuantitySpec("point_level", "=", "5.7", unit="mL", unit_dimension="volume")
        a = replace(self.base, endpoint="FVC change", focal_quantity=q,
                    comparator_quantity=replace(q, value="-81.7"))
        negative = replace(a, focal_quantity=replace(q, value="-5.7"))
        for sg in ["negative ", "MINUS ", "﹣", "⁻", "±", "± ", "∓", "+", ""] + [
                ch + space for ch in "-‐‑‒–—―−" for space in ["", " "]]:
            with self.subTest(sign=sg):
                s = f"In S1:O1 Drug X showed {sg}5.7 mL versus -81.7 mL in placebo (n = 120)."
                self.check(sg in ("+", ""), a, s)
                self.check(sg not in ("+", "", "﹣", "⁻", "±", "± ", "∓"), negative, s)

    def test_range_and_spread(self):
        for dash in "-‐‑‒–—―−":
            for middle in [dash, " " + dash + " "]:
                self.assertEqual([m.value for m in c.extract_mentions(f"5{middle}7 mL")], ["5", "7"])
        for spread in ["5.7±1.2", "5.7 ± 1.2 mL", "5.7 mL ± 1.2 mL"]:
            self.assertEqual(c.find_noncanonical_numerals(spread), [], spread)
        self.assertEqual(c.extract_mentions("negative 0 mL")[0].value, "0")

    def test_ratio_comparator(self):
        ratio = c.QuantitySpec("relative_change", "=", "0.62", unit="ratio", change_direction="decrease")
        point = c.QuantitySpec("point_level", "=", "1.0", unit="ratio", unit_dimension="ratio")
        for kind in c.RATIO_STATISTIC_KINDS:
            with self.subTest(statistic=kind):
                a = replace(self.base, statistic_kind=kind, focal_quantity=ratio, comparator_quantity=None)
                self.check(True, a)
                bad = replace(a, comparator_quantity=point)
                with self.assertRaisesRegex(ValueError, "RATIO_STATISTIC_NOT_AN_ARM_LEVEL"):
                    bad.validate(self.g.study_variables["S1"], self.g.raw_mentioned_arms_by_tuple["S1:O1"])
                self.check(False, bad)
                p = c.proposition_from_atom(bad, "P")
                self.assertIn("I3_TYPED_RATIO_STATISTIC_NOT_AN_ARM_LEVEL", str(
                    c.verify_typed_proposition_homomorphism(p, {a.outcome_tuple: bad})))

    def test_fraction_scales(self):
        for unit in ["fraction", "proportion", "ratio"]:
            q = c.QuantitySpec("point_level", "=", "0.5", unit=unit, unit_dimension="unspecified")
            a = replace(self.base, statistic_kind="proportion", focal_quantity=q, comparator_quantity=None)
            for val, ok in [("-0.5", False), ("0", True), ("1", True), ("1.5", False)]:
                b = replace(q, value=val)
                self.check(ok, replace(a, focal_quantity=b))
                self.check(ok, replace(a, comparator_quantity=b))
            for op, val, ok in [(">", "1", False), ("<", "0", False), (">=", "1", True), ("<=", "0", True)]:
                b = replace(q, kind="censored_observation", relation=op, value=val)
                self.check(ok, replace(a, focal_quantity=b))
            interval = c.QuantitySpec("interval_bound", lower="0", upper="1", unit=unit, unit_dimension="unspecified")
            self.check(True, replace(a, focal_quantity=interval))
            self.check(False, replace(a, focal_quantity=replace(interval, upper="1.5")))
            self.check(False, replace(a, focal_quantity=replace(interval, lower="-0.5")))

    def test_arm_identity(self):
        gate = c.ProspectiveFalsifierGate("G-HR", ("system",), ("Arm X", "Arm Y"), "Readout", "> 0")
        gate.validate(self.g.lattice.axis_posets)
        for pair in [("HR arm", "hr arm"), ("ARM A ", " Arm a")]:
            with self.assertRaisesRegex(ValueError, "two distinct"):
                replace(gate, head_to_head_arms=pair).validate(self.g.lattice.axis_posets)

    def test_vitamin_suffix(self):
        norm = c.normalize_endpoint_name
        for prefix in ("Vitamin", "25-hydroxyvitamin", "1,25-dihydroxyvitamin"):
            self.assertEqual(norm(prefix + " D concentration"), norm(prefix + " d concentration"))
        self.assertNotEqual(norm("12 mM"), norm("12 mm"))
        self.assertNotEqual(norm("12 D"), norm("12 d"))
