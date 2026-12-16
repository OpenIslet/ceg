"""Independent review of author-time errors with fresh section and claim digests."""
import json
import unittest
from dataclasses import replace
from decimal import localcontext
from pathlib import Path

import ceg_reference as c

FIXTURE = Path(__file__).resolve().parents[1] / "examples/minimal_valid_package.json"


class ReviewLimits(unittest.TestCase):
    def setUp(self):
        pkg = c.load_ceg_package_from_json(FIXTURE)
        self.graph, self.record = pkg["graph"], pkg["records"][0]
        self.atom = self.graph.atoms["S1:O1"]

    def evaluate(self, atom, sentence=None, claimed_endpoint=None):
        graph = replace(self.graph, atoms={"S1:O1": atom})
        prop = c.proposition_from_atom(atom, "P1")
        if claimed_endpoint is not None:
            prop = replace(prop, claimed_endpoint=claimed_endpoint)
        r = replace(self.record, typed_propositions=(prop,),
                    prose_sentences=() if sentence is None else (sentence,))
        signed = c.populate_claim_attestation(r, graph.atoms, graph.arm_aliases)
        corpus = c.settled_corpus_from_graph(graph, "review")
        args = graph, corpus, corpus, [], [signed]
        report = c.verify_ceg_package(*args, section_digests=c.compute_ceg_section_digests(*args))
        self.assertTrue(report["section_digests_checked"])
        self.assertEqual(report["record_reports"][0].promotion_decision,
                         "PROMOTE_QUANTITATIVE_PARAMETER" if report["passed"] else "REJECT_INADMISSIBLE_OR_INVALID")
        return report["passed"]

    def test_probability_is_never_licensed_by_a_prefix(self):
        for statistical_text, stated, expected in [
            ("P = 0.000012", "0.000012", True),
            ("95% CI 0.2 to 0.5; P = 0.12", "0.12", True),
            ("p = 0.000012", "0.12", False),
            ("P = 0.12e-4", "0.12", False),
            ("P = 0.12E-4", "0.12", False),
            ("P = 0.12 × 10^-4", "0.12", False),
            ("p = 1.2e-4", "1.2", False),
            ("p = 0.12%", "0.12", False),
            ("p = 0.12-0.24", "0.12", False),
            ("p = 0.12 to 0.24", "0.12", False),
            ("p = 0.12, 0.24", "0.12", False),
            ("p = 0.12; p = 0.24", "0.24", False),
            ("p = 1.2", "1.2", False),
            ("p = -0.12", "-0.12", False),
        ]:
            with self.subTest(statistic=statistical_text, prose=stated):
                atom = replace(self.atom, p_value_or_interval=statistical_text)
                self.assertEqual(self.evaluate(atom, f"In S1:O1 p = {stated}."), expected)

    def test_ratio_domain_and_bound_compatibility(self):
        for statistic in c.RATIO_STATISTIC_KINDS:
            for kind, fields, expected in [
                ("interval_bound", dict(lower="-4", upper="-1"), False),
                ("interval_bound", dict(lower="0.2", upper="1.3"), True),
                ("censored_observation", dict(relation="<", value="-2"), False),
                ("censored_observation", dict(relation="<", value="0"), False),
                ("censored_observation", dict(relation=">", value="0"), True),
                ("relative_change", dict(relation=">", value="2", change_direction="decrease"), False),
                ("relative_change", dict(relation="<", value="1", change_direction="neutral"), False),
                ("relative_change", dict(relation="<=", value="1", change_direction="neutral"), True),
                ("relative_change", dict(relation=">", value="1", change_direction="increase"), True),
                ("relative_change", dict(relation="=", value="0.62", change_direction="decrease"), True),
            ]:
                with self.subTest(statistic=statistic, kind=kind, fields=fields):
                    q = c.QuantitySpec(kind, unit="ratio", unit_dimension="ratio", **fields)
                    a = replace(self.atom, statistic_kind=statistic, focal_quantity=q, comparator_quantity=None)
                    self.assertEqual(self.evaluate(a), expected)

    def test_unit_case_in_compound_endpoint(self):
        for first, second, expected in [("mM", "mm", False), ("mM/s", "mm/s", False),
                                       ("mM/min", "mm/min", False), ("nM/kg", "nm/kg", False),
                                       ("mM/s", "mM/s", True)]:
            with self.subTest(first=first, second=second):
                a = replace(self.atom, endpoint="Rate at "+first)
                self.assertEqual(self.evaluate(a, claimed_endpoint="rate at "+second), expected)

    def test_decimal_precision(self):
        for precision, source, wrong in [(28, "12.40000000000000000000000000000001", "12.4"),
                                         (2, "12.4", "12.1")]:
            with localcontext() as ctx:
                ctx.prec = precision
                a = replace(self.atom, focal_quantity=replace(self.atom.focal_quantity, value=source))
                for shown in (source, wrong):
                    line = f"In S1:O1 the endpoint Serum biomarker concentration was {shown} ng/mL versus 24.8 ng/mL."
                    with self.subTest(precision=precision, source=source, shown=shown):
                        self.assertEqual(self.evaluate(a, line), shown == source)

    def test_bad_attested_in_memory_record_returns_rejection(self):
        for n in (120.0, 2**53):
            with self.subTest(sample_size=n):
                p = replace(self.record.typed_propositions[0], claimed_sample_size=n)
                r = replace(self.record, typed_propositions=(p,), attestation_sha256="0"*64)
                report = self.graph.verify_synthesis_record(r)
                self.assertFalse(report.passed_all_invariants)
                self.assertIn("I1_MALFORMED_RECORD_FIELD", str(report.violations))
