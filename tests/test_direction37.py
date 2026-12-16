"""Paired signed-change, event and clinical direction checks, outside the benchmarks."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
if not (ROOT / "ceg_reference.py").is_file():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
import ceg_reference as c
import ceg_real_text_evaluation as rt


class Direction37(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads((ROOT / "examples/minimal_valid_package.json").read_text())
        cls.clinical = rt.build_real_text_corpus()
        cls.records = {case.case_id: case.record
                       for case in rt.build_track_b_cases(cls.clinical[0])}

    def check(self, case, sentence, expect):
        with self.subTest(case=case, sentence=sentence):
            if case.startswith("TB-"):
                graph, initial, settled, events = self.clinical
                rec = replace(self.records[case], prose_sentences=(sentence,))
            else:
                package = c.load_ceg_package_from_json(self.raw)
                graph = package["graph"]
                atom = graph.atoms["S1:O1"]
                endpoint = "Annual rate of decline in FVC"
                unit, dim = "mL/year", "flow_decline"
                focal, comp = "-114.7", "-239.9"
                if case == "reverse":
                    focal, comp = comp, focal
                if case == "score":
                    endpoint = "Symptom score"
                    unit, dim = "ng/mL", "concentration"
                    focal, comp = "24.8", "12.4"
                atom = replace(
                    atom, endpoint=endpoint, sample_size=100,
                    polarity="favorable" if case == "slope" else "unfavorable",
                    provenance=replace(atom.provenance, verbatim_quote="Synthetic direction control"),
                    focal_quantity=replace(atom.focal_quantity, value=focal, unit=unit, unit_dimension=dim),
                    comparator_quantity=replace(atom.comparator_quantity, value=comp, unit=unit, unit_dimension=dim))
                graph.atoms = {atom.outcome_tuple: atom}
                graph.studies[atom.study_id] = atom.context
                rec = replace(package["records"][0], requests_direct_quantitative_promotion=True,
                              supporting_tuples=(atom.outcome_tuple,), prose_sentences=(sentence,),
                              typed_propositions=(c.proposition_from_atom(atom, "P1"),))
                initial = settled = c.settled_corpus_from_graph(graph, "test")
                events = ()
            rec = c.populate_claim_attestation(rec, graph.atoms, graph.arm_aliases)
            args = graph, initial, settled, events, [rec]
            result = c.verify_ceg_package(*args, section_digests=c.compute_ceg_section_digests(*args))
            self.assertTrue(result["section_digests_checked"])
            self.assertEqual(result["passed"], expect, result["violations"])
            report = result["record_reports"][0]
            self.assertEqual(report.passed_all_invariants, expect)
            self.assertEqual(report.promotion_decision == "PROMOTE_QUANTITATIVE_PARAMETER", expect)
            if not expect:
                self.assertIn("I3_", str(report.violations))

    def test_loss_magnitude(self):
        for token, expect in (("smaller", True), ("greater", False)):
            self.check("slope", f"In S1:O1 FVC decline was {token} with Drug X (-114.7 mL/year) "
                       "than with placebo (-239.9 mL/year).", expect)
        for token, expect in (("more", True), ("less", False)):
            self.check("slope", f"In S1:O1 FVC declined {token} with placebo (-239.9 mL/year) "
                       "than with Drug X (-114.7 mL/year).", expect)
        for case, focal, comp in (("slope", "-114.7", "-239.9"), ("reverse", "-239.9", "-114.7")):
            for token, better in (("slowed FVC decline", True), ("accelerated FVC loss", False),
                                  ("did not worsen the annual rate of decline in FVC", True)):
                self.check(case, f"In S1:O1 Drug X {token}, {focal} mL/year versus "
                           f"{comp} mL/year in placebo (n = 100).", better == (case == "slope"))

    def test_change_endpoint(self):
        for claim, expect in (("nintedanib reduced the annual rate of decline in FVC,", True),
                              ("FVC declined less with nintedanib,", True),
                              ("FVC declined more with nintedanib,", False),
                              ("nintedanib accelerated annual FVC change to", False)):
            self.check("TB-VAL-01", f"In R101:O1 {claim} -114.7 mL/year versus -239.9 mL/year in "
                       "placebo across 513 patients, while in R101:O2 the rate was -113.6 mL/year "
                       "versus -207.3 mL/year.", expect)

    def test_judgement(self):
        for phrase in ("caused lung function deterioration", "caused lung function impairment",
                       "caused lung function exacerbation", "was clinically inferior", "was detrimental",
                       "aggravated the annual rate of decline in FVC"):
            self.check("slope", f"In S1:O1 Drug X {phrase}, -114.7 mL/year versus "
                       "-239.9 mL/year in placebo (n = 100).", False)
        for phrase in ("improved", "had a clinically meaningful improvement in", "had a beneficial effect on",
                       "was superior on", "was non-inferior on", "was neutral on"):
            self.check("score", f"In S1:O1 Drug X {phrase} symptom score, 24.8 ng/mL versus "
                       "12.4 ng/mL in placebo (n = 100).", False)
        for denial in ("it is false that ", "there was no statistically or clinically significant evidence that ", ""):
            self.check("score", f"In S1:O1 {denial}symptom score worsened with Drug X, 24.8 ng/mL "
                       "versus 12.4 ng/mL in placebo (n = 100).", not denial)

    def test_event_and_attribution(self):
        case = "TB-VAL-05-RENAL"
        for phrase, expect in (("renal function worsened among", True), ("renal function worsened in", True),
                               ("worsening renal function affected", True),
                               ("worsening renal function increased to", False),
                               ("renal function worsened more in", False)):
            self.check(case, f"In R202:O3 {phrase} 1.4% of the sacubitril-valsartan group "
                       "versus 2.7% of the valsartan group.", expect)
        for a, b, expect in (("sacubitril-valsartan", "valsartan", True),
                             ("valsartan", "sacubitril-valsartan", False)):
            self.check(case, f"In R202:O3 renal function worsened in the {a} group (1.4%) "
                       f"versus the {b} group (2.7%).", expect)
        for word, expect in (("increase", True), ("decrease", False)):
            self.check(case, f"In R202:O3 there was no {word} in worsening renal function with "
                       "sacubitril-valsartan, 1.4% versus 2.7% with valsartan.", expect)


if __name__ == "__main__":
    unittest.main()
