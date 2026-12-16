"""Targeted v3.8 direction, arm and effect-role controls outside the benchmarks."""
from dataclasses import replace
from pathlib import Path
import unittest

import ceg_reference as c
import ceg_real_text_evaluation as rt
import domain_vignettes as dv


class Direction38(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = rt.build_real_text_corpus()
        cls.clinical = {z.case_id: z.record for z in rt.build_track_b_cases(cls.corpus[0])}
        cls.drug = dv.build_drug_development_vignette()

    def check(self, key, sentence, expected):
        with self.subTest(key=key, sentence=sentence):
            if key.startswith("TB-"):
                args = self.corpus
                rec = replace(self.clinical[key], prose_sentences=(sentence,))
            else:
                if key in ("base", "fold"):
                    pkg = c.load_ceg_package_from_json(Path(c.__file__).parent / "examples/minimal_valid_package.json")
                    g = pkg["graph"]
                    a = replace(g.atoms["S1:O1"], sample_size=100)
                    if key == "fold":
                        q = c.QuantitySpec("relative_change", "=", "72.0", unit="%", change_direction="decrease")
                        a = replace(a, statistic_kind="fold_change", focal_quantity=q, comparator_quantity=None)
                    g.atoms = {a.outcome_tuple: a}
                    m = c.settled_corpus_from_graph(g, "control")
                    args = g, m, m, []
                else:
                    d = self.drug
                    a = d.graph.atoms[key]
                    args = d.graph, d.initial_corpus, d.settled_corpus, d.patch_events
                rec = c.SynthesisClaimRecord(
                    record_id="DIR-CHECK", polarity="SUPPORTS", target_context=a.context,
                    supporting_tuples=(a.outcome_tuple,), counterevidence_tuples=(), prose_sentences=(sentence,),
                    typed_propositions=(c.proposition_from_atom(a, "P1"),), requests_direct_quantitative_promotion=True)
            signed = c.populate_claim_attestation(rec, args[0].atoms, args[0].arm_aliases)
            inputs = (*args, [signed])
            z = c.verify_ceg_package(*inputs, section_digests=c.compute_ceg_section_digests(*inputs))
            self.assertTrue(z["section_digests_checked"])
            self.assertEqual(z["passed"], expected, z["violations"])
            r = z["record_reports"][0]
            self.assertEqual(r.passed_all_invariants, expected)
            self.assertEqual(r.promotion_decision == "PROMOTE_QUANTITATIVE_PARAMETER", expected)
            if not expected:
                self.assertIn("I3_", str(r.violations))

    def test_preposed_reference(self):
        for phrase, ok in (("relative to vehicle slices PRO-C3 was higher", False),
                           ("compared with vehicle slices PRO-C3 increased to", False),
                           ("compared with vehicle slices PRO-C3 was lower", True),
                           ("relative to vehicle slices PRO-C3 decreased to", True)):
            self.check("S103:O1", f"In S103:O1 {phrase} 29.4 ng/mL versus 48.6 ng/mL.", ok)
        for phrase, ok in (("were lower", False), ("improved", False), ("were higher", True)):
            self.check("S104:O3", f"In S104:O3 compared with placebo gastrointestinal events {phrase} "
                       "(18.8% versus 9.4%).", ok)

    def test_signed_volume_change(self):
        for phrase, ok in (("caused greater FVC loss", False), ("accelerated FVC loss", False),
                           ("reduced FVC decline", True), ("increased FVC", False)):
            self.check("S104:O1", f"In S104:O1 NX-410 {phrase} (-28.5 mL versus -84.0 mL in the placebo arm).", ok)
        for degree, ok in (("smaller", True), ("greater", False)):
            self.check("S104:O1", f"In S104:O1 FVC decline was {degree} with NX-410 (-28.5 mL) "
                       "than with placebo (-84.0 mL).", ok)
        # The original SYN-CLIN-01 includes the plain description "declined -84.0 mL".
        self.assertTrue(self.drug.graph.verify_synthesis_record(self.drug.valid_records[0]).passed_all_invariants)

    def test_signed_flow_change(self):
        for phrase, ok in (("compared with placebo FVC decline was smaller", True),
                           ("compared with placebo FVC decline was greater", False),
                           ("nintedanib attenuated FVC decline", True),
                           ("nintedanib increased FVC", False)):
            self.check("TB-VAL-01", f"In R101:O1 {phrase} (-114.7 mL/year versus -239.9 mL/year) "
                       "across 513 patients, while in R101:O2 the rate was -113.6 mL/year versus -207.3 mL/year.", ok)
        for phrase, ok in (("decline was significantly slower", True), ("declined slower", True),
                           ("declined faster", False), ("decline was significantly faster", False)):
            self.check("TB-VAL-01", f"In R101:O1 FVC {phrase} with nintedanib (-114.7 mL/year) than with placebo "
                       "(-239.9 mL/year) across 513 patients, while in R101:O2 the rate was -113.6 mL/year "
                       "versus -207.3 mL/year.", ok)

    def test_local_arm_attribution(self):
        for verb in ("demonstrated", "averaged", "consistently had", "exhibited"):
            for first, second, ok in (("Drug X", "placebo", True), ("placebo", "Drug X", False)):
                self.check("base", f"In S1:O1 Drug X compared with placebo showed {first} {verb} "
                           f"12.4 ng/mL and {second} {verb} 24.8 ng/mL (n = 100).", ok)
        self.check("S103:O1", "In S103:O1 vehicle slices differed from treated slices: treated slices exhibited "
                   "48.6 ng/mL versus vehicle slices which exhibited 29.4 ng/mL.", False)
        for x, y, ok in (("29.4", "48.6", True), ("48.6", "29.4", False)):
            self.check("S103:O1", f"In S103:O1 compared with vehicle slices, treated slices lowered PRO-C3 "
                       f"to {x} ng/mL versus {y} ng/mL.", ok)

    def test_event_attribution(self):
        for extra in ("no significant", "no statistically significant", "no clinically meaningful"):
            self.check("TB-VAL-05-RENAL", f"In R202:O3 there was {extra} worsening renal function in "
                       "the sacubitril-valsartan group (1.4%) versus the valsartan group (2.7%).", False)
        for x, y, ok in (("2.7", "1.4", True), ("1.4", "2.7", False)):
            self.check("TB-VAL-05-RENAL", f"In R202:O3 renal function worsened in {x}% of the valsartan group "
                       f"versus {y}% of the sacubitril-valsartan group.", ok)
            self.check("TB-VAL-05-RENAL", f"In R202:O3 renal function worsened in the valsartan group ({x}%) "
                       f"versus the sacubitril-valsartan group ({y}%).", ok)

    def test_effect_role(self):
        for phrase, ok in (("was 72.0%", False), ("showed a relative reduction of 72.0%", True)):
            self.check("fold", f"In S1:O1 Drug X serum biomarker {phrase} (n = 100).", ok)
        for phrase, ok in (("achieved a relative reduction in absolute percentage points of 47.9%", False),
                           ("reduced the proportion of patients with FVC decline or death by 47.9% relative to placebo", True)):
            self.check("TB-VAL-02", f"In R102:O1 pirfenidone {phrase} across 555 patients, and in R102:O2 "
                       "pirfenidone produced a 132.5% relative increase in the proportion of patients with no FVC decline.", ok)

