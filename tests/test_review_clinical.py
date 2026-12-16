"""Clinical and statistical scope checks for the v3.4 review candidate."""
from dataclasses import replace
import unittest

import ceg_real_text_evaluation as evaluation
import ceg_reference as ref
import domain_vignettes


class ReviewClinicalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph, cls.before, cls.after, cls.events = evaluation.build_real_text_corpus()
        cls.cases = {c.case_id: c for c in evaluation.build_track_b_cases(cls.graph)}

    def verdict(self, key):
        verdicts, failures = evaluation._eval_track_b_case(
            self.cases[key], self.graph, self.before, self.after, self.events,
            ref.ledger_sha256(self.events),
        )
        return verdicts["V3_full_ceg"], failures

    def test_strata(self):
        expected = {
            "R101:O1": ("treated_fvc", 513), "R101:O2": ("treated_fvc", 548),
            "R101:O3": ("safety_as_treated", 513), "R101:O4": ("safety_active_only", 638),
            "R202:O2": ("paired_nyha_visits", 4618),
            "R103:O1": ("no_background_antifibrotic_at_baseline", 72),
            "R103:O2": ("background_antifibrotic_subgroup", 73),
        }
        for key, pair in expected.items():
            with self.subTest(key=key):
                atom = self.graph.atoms[key]
                self.assertEqual((atom.context.get("population_stratum"), atom.sample_size), pair)
                overall = self.graph.studies[atom.study_id]
                for source, target in ((overall, atom.context), (atom.context, overall)):
                    code, axes = self.graph.lattice.evaluate_transfer(source, target)
                    self.assertNotEqual(code, "DIRECT_MATCH")
                    self.assertEqual(axes, ("population_stratum",))

    def test_paired_visit_control(self):
        verdict, reasons = self.verdict("TB-VAL-05")
        self.assertFalse(verdict)
        self.assertTrue(any(r.startswith("I4_ILLEGAL_QUANTITATIVE_PROMOTION") for r in reasons))
        for end in ("NYHA", "RENAL"):
            self.assertTrue(self.verdict("TB-VAL-05-" + end)[0])

    def test_survival_tests_are_separate(self):
        cases = evaluation.build_track_a_verbatim_cases()
        results = evaluation.accompanying_analyses(cases)
        self.assertEqual(set(results), {"R201:O1","R201:O2","R201:O3","R203:O1","R301:O1","R302:O1"})
        for key, row in results.items():
            self.assertIsNone(self.graph.atoms[key].p_value_or_interval)
            self.assertIsNone(row["named_test"])
            self.assertFalse(row["eligible_for_descriptive_grounding"])
            self.assertEqual(row["p_relation"], "=" if key == "R203:O1" else "<")
        moved = [replace(c, verbatim_sentence=c.verbatim_sentence.replace("0.84;", "0.81;"))
                 if c.sentence_id == "TA-R201-2" else c for c in cases]
        with self.assertRaises(RuntimeError):
            evaluation.accompanying_analyses(moved)

    def test_typed_ratio_regression_pairs(self):
        for key in ("R301:O4", "R303:O3", "R303:O4"):
            ident = key.replace(":", "-")
            for prefix, expected in (("TB-VAL-HR-", True), ("TB-D-HR-", False)):
                case_id = prefix + ident
                r = self.cases[case_id].record
                self.assertTrue(r.requests_direct_quantitative_promotion)
                self.assertEqual(r.supporting_tuples, (key,))
                self.assertEqual(self.verdict(case_id)[0], expected)
            atom = self.graph.atoms[key]
            sent = ref.render_atom_sentence(atom)
            self.assertIn("hazard ratio", sent)
            self.assertNotIn("relative decrease", sent)
            self.assertFalse(ref.verify_prose_sentence(sent, self.graph.atoms, self.graph.arm_aliases,
                                                      study_variables=self.graph.study_variables))

    def test_vignette_comparator_and_odds(self):
        graph = domain_vignettes.build_t1d_vignette().graph
        atom = graph.atoms["R1_0202:O7"]
        self.assertEqual(atom.contrast.comparator_arms, ("VAR:R1_0202:A9_INS1_CD59KO_WTCD59", "VAR:R1_0202:IRIS1_CD59_isoform", "VAR:R1_0202:IRIS2_CD59_isoform"))
        self.assertEqual(atom.contrast.contrast_kind, "multi_arm_joint")
        self.assertEqual(atom.sample_size, 5)
        self.assertEqual(atom.focal_quantity.kind, "missing_numeric")
        ratio = ref.render_atom_sentence(graph.atoms["R1_0340:O2"])
        self.assertIn("odds ratio", ratio)
        self.assertIn("0.62", ratio)
        self.assertNotIn("relative decrease", ratio)
