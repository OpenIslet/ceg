"""Fresh graph, record and digest checks for the v3.6 numeric and prose findings."""
from dataclasses import replace
from pathlib import Path
import unittest

import ceg_reference as c


class QuantityAndProse37(unittest.TestCase):
    def setUp(self):
        fixture = Path(c.__file__).resolve().parent / "examples/minimal_valid_package.json"
        pkg = c.load_ceg_package_from_json(fixture)
        self.graph, self.record = pkg["graph"], pkg["records"][0]
        self.atom = replace(self.graph.atoms["S1:O1"], sample_size=100)

    def check(self, expected, atom, sentence=None, second=None):
        atoms = {a.outcome_tuple: a for a in (atom, second) if a is not None}
        graph = replace(self.graph, atoms=atoms, raw_mentioned_arms_by_tuple={
            t: a.contrast.focal_arms + a.contrast.comparator_arms for t, a in atoms.items()
        })
        props = tuple(c.proposition_from_atom(a, f"P{i}") for i, a in enumerate(atoms.values(), 1))
        record = replace(self.record, supporting_tuples=tuple(atoms), typed_propositions=props,
                         prose_sentences=() if sentence is None else (sentence,))
        signed = c.populate_claim_attestation(record, atoms, graph.arm_aliases)
        corpus = c.settled_corpus_from_graph(graph, "quantity-prose")
        args = graph, corpus, corpus, [], [signed]
        report = c.verify_ceg_package(*args, section_digests=c.compute_ceg_section_digests(*args))
        self.assertTrue(report["section_digests_checked"])
        self.assertEqual(report["passed"], expected, (sentence, report["record_reports"][0].violations))
        self.assertEqual(report["record_reports"][0].promotion_decision,
                         "PROMOTE_QUANTITATIVE_PARAMETER" if expected else "REJECT_INADMISSIBLE_OR_INVALID")

    def relative(self, unit, op, value, direction, kind="fold_change"):
        q = c.QuantitySpec("relative_change", op, value, unit=unit, change_direction=direction)
        return replace(self.atom, endpoint="Biomarker", statistic_kind=kind,
                       focal_quantity=q, comparator_quantity=None)

    def test_signed_log_and_multiplicative_change(self):
        for unit, op, value, direction, ok in (
            ("log2_fc", "=", "-2", "decrease", True), ("log2_fc", "≈", "-2", "decrease", True),
            ("log2_fc", "=", "0", "neutral", True), ("log2_fc", "=", "2", "increase", True),
            ("log2_fc", "=", "0", "decrease", False), ("log2_fc", "=", "2", "decrease", False),
            ("log2_fc", "≈", "5", "decrease", False), ("log2_fc", ">", "0", "decrease", False),
            ("fold", "=", "0.5", "increase", False), ("fold", "=", "5", "decrease", False),
            ("fold", "=", "0.5", "decrease", True), ("fold", "<", "1", "increase", False),
            ("%", "=", "0", "increase", False), ("%", "=", "-2", "decrease", False),
        ):
            with self.subTest(unit=unit, op=op, value=value, direction=direction):
                a = self.relative(unit, op, value, direction)
                self.check(ok, a)
                if ok:
                    self.check(True, a, c.render_atom_sentence(a))

    def test_percent_limits(self):
        for op, value, ok in ((">", "100", False), ("<", "0", False), (">=", "100", True), ("<=", "0", True)):
            q = c.QuantitySpec("censored_observation", op, value, unit="%", unit_dimension="proportion")
            self.check(ok, replace(self.atom, statistic_kind="proportion", focal_quantity=q, comparator_quantity=None))
        for direction, ok in (("increase", True), ("decrease", False)):
            self.check(ok, self.relative("%", ">", "100", direction, "relative_proportion_change"))

    def test_operators(self):
        for sign in ("=\u0338", "<\u0338", "≤\u0338", "≠", "≮", "!=", "<>"):
            self.check(False, self.atom, f"In S1:O1 Drug X showed {sign} 12.4 ng/mL versus 24.8 ng/mL in placebo.")
        self.check(True, self.atom, "In S1:O1 Drug X showed = 12.4 ng/mL versus 24.8 ng/mL in placebo.")

    def test_relative_role(self):
        atom = self.relative("%", "=", "47.9", "decrease", "relative_proportion_change")
        for phrase, ok in (
            ("achieved 47.9% relative reduction in the proportion of patients", True),
            ("showed a relative reduction in morbidity and mortality of 47.9%", True),
            ("showed a relative reduction of 47.9% in absolute percentage points", False),
            ("showed a relative reduction, resulting in a final rate of 47.9%", False),
            ("showed a relative reduction and the final proportion was 47.9%", False),
        ):
            self.check(ok, atom, f"In S1:O1 Drug X {phrase}.")

    def test_probabilities(self):
        for phrase in ("failed to show p < 0.001", "p remained above 0.001", "p was far above 0.001",
                       "p < 0.001 or higher", "p <\u0338 0.001", "p ≮ 0.001"):
            self.check(False, self.atom, f"In S1:O1 Drug X showed 12.4 ng/mL ({phrase}).")
        self.check(False, replace(self.atom, p_value_or_interval="failed to show p < 0.001"))
        for label in ("p = 0.02 (two-tailed)", "p < 0.001 (chi-square)", "p = 0.004 (Wilcoxon)"):
            self.check(True, replace(self.atom, p_value_or_interval=label),
                       f"In S1:O1 Drug X showed 12.4 ng/mL ({label}).")

    def test_repeated_subjects(self):
        for verb in ("yielded", "patients had", "participants showed"):
            start = "In S1:O1 Drug X compared with placebo showed"
            self.check(False, self.atom, f"{start} placebo {verb} 12.4 ng/mL and Drug X {verb} 24.8 ng/mL.")
            self.check(True, self.atom, f"{start} Drug X {verb} 12.4 ng/mL and placebo {verb} 24.8 ng/mL.")

    def test_respectively(self):
        first = replace(self.atom, p_value_or_interval="p = 0.50")
        second = replace(self.atom, atom_id="ATOM:S1:O2", outcome_tuple="S1:O2", comparator_quantity=None,
                         focal_quantity=replace(self.atom.focal_quantity, value="50.0"))
        start = "S1:O1 and S1:O2 measured"
        for unit in ("mmol/L", "ng/mL"):
            self.check(unit == "ng/mL", first, f"{start} ({unit}) 12.4 and 50.0, respectively.", second)
        for quantifier in ("all p", "each p", "both p", "all p-values", "p-values were"):
            s = f"{start} 12.4 ng/mL and 50.0 ng/mL, respectively ({quantifier} < 0.001)."
            self.check(False, first, s, second)
            self.check(True, self.atom, s, second)

    def test_multiple_signs(self):
        q = c.QuantitySpec("point_level", "=", "-28.5", unit="mL", unit_dimension="volume")
        a = replace(self.atom, endpoint="Volume change", focal_quantity=q, comparator_quantity=None)
        self.check(True, a, "In S1:O1 Drug X volume change was −28.5 mL.")
        for sign in "-‐‑‒–−":
            self.check(False, a, f"In S1:O1 Drug X volume change was minus {sign}28.5 mL.")

    def test_postfix(self):
        q = c.QuantitySpec("interval_bound", lower="50", upper="150", unit="uM", unit_dimension="molarity")
        a = replace(self.atom, endpoint="IC50", statistic_kind="observed_range",
                    focal_quantity=q, comparator_quantity=None)
        for suffix in ("or under", "and below", "or over", "at most", "at least"):
            self.check(False, self.atom, f"In S1:O1 Drug X had 12.4 ng/mL {suffix} versus 24.8 ng/mL in placebo.")
            self.check(False, a, f"In S1:O1 IC50 was 50 uM {suffix}.")
        censored = replace(self.atom.focal_quantity, kind="censored_observation", relation="<=")
        self.check(True, replace(self.atom, focal_quantity=censored), "In S1:O1 Drug X had 12.4 ng/mL or under.")


if __name__ == "__main__":
    unittest.main()
