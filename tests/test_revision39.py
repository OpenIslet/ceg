"""Regression cases from the scientific review of proof 1."""
from dataclasses import replace
import unittest
from pathlib import Path
import ceg_reference as c
import ceg_real_text_evaluation as e
import ceg_synthetic_benchmark as b

class Revision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g,cls.start,cls.end,cls.events=e.build_real_text_corpus()
        cls.val={x.case_id:x.record for x in e.build_track_b_cases(cls.g) if not x.is_adversarial}
        cls.a=c.load_ceg_package_from_json(Path(__file__).resolve().parents[1]/'examples/pinned_example.json')['graph'].atoms['S1:O1']

    def decision(self,r):
        r=c.populate_claim_attestation(r,self.g.atoms,self.g.arm_aliases)
        args=self.g,self.start,self.end,self.events,[r]
        return c.verify_ceg_package(*args,section_digests=c.compute_ceg_section_digests(*args))

    def test_shared_joint(self):
        arms=(*self.a.contrast.focal_arms,*self.a.contrast.comparator_arms,'VAR:S1:third')
        row=replace(self.a,contrast=c.MultiArmContrast(arms,(),'multi_arm_joint'))
        with self.assertRaisesRegex(ValueError,'COMPARATOR_QUANTITY_WITHOUT_ARM'):
            row.validate(set(arms),arms)
        replace(row,comparator_quantity=None).validate(set(arms),arms)

    def test_range(self):
        a=self.a
        arms=(*a.contrast.focal_arms,*a.contrast.comparator_arms)
        rng=c.QuantitySpec('interval_bound',lower='10',upper='20',unit='ng/mL',unit_dimension='mass_concentration')
        row=replace(a,statistic_kind='observed_range',focal_quantity=rng)
        with self.assertRaisesRegex(ValueError,'OBSERVED_RANGE_REQUIRES_LIMITS'):
            row.validate(set(arms),arms)
        replace(row,comparator_quantity=rng).validate(set(arms),arms)

    def test_source_assumptions(self):
        d=self.decision(self.val['TB-VAL-09'])
        self.assertTrue(d['passed'])
        row=d['decision_evidence']['view']['claims'][0]['observations'][0]
        self.assertTrue(row['source']['simulated_source_credential'])
        self.assertFalse(row['source']['primary_verified_as_declared'])
        self.assertIn('SIMULATED_SOURCE_CREDENTIAL',row['review_flags'])

    def test_transfer(self):
        r=self.val['TB-VAL-09']
        for k,v in [('readout_level','molecular_potency'),('followup_horizon','short_term_4_to_12w')]:
            ctx=c.ContextSignature({**r.target_context.axes,k:v})
            z=self.decision(replace(r,target_context=ctx))
            self.assertFalse(z['passed'])
            self.assertIn('I4_',str(z['violations']))

    def test_level(self):
        g=b._residual_cases()[0].graph
        for s,ok in [('the level',False),('forced vital capacity',False),('the change in forced vital capacity',True)]:
            errs=c.verify_prose_sentence('In C900:O1 at week 12 '+s+' was -25.5 mL.',g.atoms,g.arm_aliases)
            self.assertEqual(not errs,ok,errs)
