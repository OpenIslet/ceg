"""Package-level controls for ordered observations, p-value scope and test annotations."""
from dataclasses import replace
from pathlib import Path
import unittest

import ceg_reference as c
import ceg_real_text_evaluation as evaluation


class OrderedMeasurements(unittest.TestCase):
    def setUp(self):
        raw = c.load_ceg_package_from_json(Path(c.__file__).resolve().parent / "examples/minimal_valid_package.json")
        self.graph = raw["graph"]
        self.record = raw["records"][0]
        self.a = replace(self.graph.atoms["S1:O1"], sample_size=100)
        self.first = replace(self.a, sample_size=42, p_value_or_interval="p = 0.50")
        self.second = replace(self.a, atom_id="ATOM:S1:O2", outcome_tuple="S1:O2",
                              endpoint="Secondary biomarker concentration",
                              focal_quantity=replace(self.a.focal_quantity, value="50.0"),
                              comparator_quantity=None, sample_size=77)
        self.head = "S1:O1 and S1:O2 measured "
        self.single = "In S1:O1 Drug X reduced serum biomarker to 12.4 ng/mL versus 24.8 ng/mL in placebo "

    def check(self, ok, sentence, *obs, code=None):
        atoms = {a.outcome_tuple: a for a in obs}
        graph = replace(self.graph, atoms=atoms, raw_mentioned_arms_by_tuple={
            t: a.contrast.focal_arms + a.contrast.comparator_arms for t, a in atoms.items()
        })
        props = tuple(c.proposition_from_atom(a, f"P{i}") for i, a in enumerate(obs))
        rec = replace(self.record, supporting_tuples=tuple(atoms), typed_propositions=props,
                      prose_sentences=() if sentence is None else (sentence,))
        rec = c.populate_claim_attestation(rec, atoms, graph.arm_aliases)
        corpus = c.settled_corpus_from_graph(graph, "ordered-measurements")
        self.package(ok, sentence, (graph, corpus, corpus, (), [rec]), code)

    def package(self, ok, sentence, args, code=None):
        z = c.verify_ceg_package(*args, section_digests=c.compute_ceg_section_digests(*args))
        report = z["record_reports"][0]
        self.assertTrue(z["section_digests_checked"])
        self.assertEqual((z["passed"], report.passed_all_invariants), (ok, ok), (sentence, report.violations))
        self.assertEqual(report.promotion_decision, "PROMOTE_QUANTITATIVE_PARAMETER" if ok
                         else "REJECT_INADMISSIBLE_OR_INVALID")
        if code:
            self.assertIn(code, str(report.violations), sentence)

    def test_respectively_postfix(self):
        self.check(True, self.head + "12.4 ng/mL and 50.0 ng/mL, respectively.", self.first, self.second)
        for desc in ("12.4 ng/mL or less and 50.0 ng/mL", "12.4 ng/mL and 50.0 ng/mL or more",
                     "12.4 ng/mL at most and 50.0 ng/mL", "12.4 ng/mL and less and 50.0 ng/mL",
                     "12.4 ng/mL and less than 50.0 ng/mL", "12.4 ng/mL, 50.0 ng/mL at least"):
            self.check(False, self.head + desc + ", respectively.", self.first, self.second,
                       code="I3_CLAUSE_INEQUALITY_MISMATCH")
        self.check(False, self.head + "12.4 ng/mL 50.0 ng/mL, respectively.", self.first, self.second,
                   code="I3_CLAUSE_RESPECTIVELY_DELIMITER")

    def test_respectively_postfix_roles(self):
        graph, start, end, events = evaluation.build_real_text_corpus()
        original = next(t.record for t in evaluation.build_track_b_cases(graph) if t.case_id == "TB-VAL-02")
        for ok, text in [
            (True, "47.9% relative reduction and 132.5% relative increase"),
            (True, "a relative reduction of 47.9% and a relative increase of 132.5%"),
            (False, "a relative reduction of 47.9% percentage points and a relative increase of 132.5% percentage points"),
            (False, "a relative reduction of 47.9% and a relative increase of 132.5% percentage points"),
            (False, "47.9% relative increase and 132.5% relative reduction"),
        ]:
            s = f"R102:O1 and R102:O2 showed {text}, respectively."
            rec = c.populate_claim_attestation(replace(original, prose_sentences=(s,)), graph.atoms, graph.arm_aliases)
            self.package(ok, s, (graph, start, end, events, [rec]))

    def test_shared_and_local_probabilities(self):
        head = self.head + "12.4 ng/mL and 50.0 ng/mL, respectively "
        for claim in ("p < 0.001 in both", "both comparisons p < 0.001", "overall p < 0.001",
                      "p < 0.001 for each", "p < 0.001", "p < 0.001 in all"):
            self.check(False, head + f"({claim}).", self.first, self.second, code="I3_RESPECTIVELY_PROBABILITY")
            self.check(True, head + f"({claim}).", self.a, self.second)
        for p in ("p = 0.50", "p was 0.50", "p < 0.001", "p < 0.50"):
            s = self.head + f"12.4 ng/mL ({p}, n=42) and 50.0 ng/mL (p < 0.001, n=77), respectively."
            self.check(p in ("p = 0.50", "p was 0.50"), s, self.first, self.second)

    def test_copulas_and_verbal_bounds(self):
        for phrase in ("p was 0.001", "p-value was 0.001", "P is 0.001", "P value is 0.001"):
            s = self.single + f"({phrase}, n = 100)."
            self.check(False, s, self.a, code="I3_CLAUSE_P_VALUE_MISMATCH")
            self.check(True, s, replace(self.a, p_value_or_interval="P = 0.001"))
        self.check(True, self.single + "(p was < 0.001, n = 100).", self.a)
        for phrase in ("p did not fall below 0.001", "p failed to fall below 0.001",
                       "p approached 0.001", "p does not approach 0.001"):
            self.check(False, self.single + f"({phrase}, n = 100).", self.a, code="I3_CLAUSE_P_VALUE_MISMATCH")

    def test_scoped_non_significance(self):
        for phrase in ("(n = 100); this did not reach statistical significance (p < 0.001).",
                       "(non-significant, p < 0.001, n = 100).", "was not statistically significant (p < 0.001)."):
            self.check(False, self.single + phrase, self.a, code="I3_CLAUSE_P_VALUE_MISMATCH")
            self.check(True, self.single + phrase.replace("< 0.001", "= 0.50"),
                       replace(self.a, p_value_or_interval="p=0.5"))

    def test_metadata_syntax_is_not_a_sample_override(self):
        for text in ("p = 0.02 (Mann-Whitney)", "p = 0.02 (Student's t-test)", "p = 0.02 (Mann–Whitney U test)",
                     "p = 0.005, 95% CI 0.41 to 0.89; n=305"):
            atom = replace(self.a, p_value_or_interval=text)
            self.check(True, None, atom)
            self.check(True, self.single + f"({text.split(',')[0]}).", atom)
            self.check(False, self.single + "(n = 305).", atom)
        for suffix in (" (Mann-Whitney) or less", " (Student's t-test); p = 0.01", " (unrecognized)"):
            self.check(False, None, replace(self.a, p_value_or_interval="p = 0.02" + suffix))
