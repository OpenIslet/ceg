"""Fixed source assignments are independently checked outside generic context validation."""
import unittest
from dataclasses import replace
import domain_vignettes as d
import ceg_reference as c

class SourceRoles(unittest.TestCase):
    def setUp(self):
        self.b=d.build_t1d_vignette()
        self.g=self.b.graph
        self.clin,self.h1,self.h2,self.h4=self.b.valid_records
    def checked(self,r):
        r=c.populate_claim_attestation(r,self.g.atoms,self.g.arm_aliases)
        return self.g.verify_synthesis_record(r)
    def test_scoping_cannot_receive_a_hold(self):
        self.assertIsNone(self.h1.prospective_gate)
        narrow=replace(self.h1,supporting_tuples=('R1_0141:O9',),
                       counterevidence_tuples=('R1_0340:O2','R1_0116:O1'),
                       prospective_gate=self.h2.prospective_gate)
        r=self.checked(narrow)
        self.assertEqual(r.promotion_decision,'QUALITATIVE_SCOPING_ONLY')
        self.assertEqual(len(r.transfer_classes),3)
        # The same safeguard applies when every citation clears the floor.
        self.assertEqual(self.checked(replace(self.h2,polarity='SCOPING_QUALIFICATION')).promotion_decision,
                         'QUALITATIVE_SCOPING_ONLY')
    def test_h4_role_change_cannot_bypass_floor(self):
        self.assertTrue(any('surface expression question' in x for x in self.h4.prose_sentences))
        r=self.checked(replace(self.h4,polarity='CANDIDATE_UPGRADE',supporting_tuples=('R1_0098:O8',),
            counterevidence_tuples=('R1_0202:O7',),prospective_gate=self.h2.prospective_gate))
        self.assertEqual(r.transfer_classes['R1_0202:O7'],'INADMISSIBLE_TRANSFER')
        self.assertIn('I4_INADMISSIBLE_CONTEXT_TRANSFER',str(r.violations))
    def test_h2_fixed_support_and_previous_lock(self):
        self.assertEqual(self.h2.supporting_tuples,('R1_0215:O7',))
        self.assertEqual(self.h2.counterevidence_tuples,())
        self.assertEqual(self.checked(self.h2).promotion_decision,'HOLD_FOR_PROSPECTIVE_FALSIFIER')
        b=self.b
        args=self.g,b.initial_corpus,b.settled_corpus,b.patch_events
        lock=c.compute_ceg_section_digests(*args,b.valid_records)
        other='R1_0214:O12'
        wrong=replace(self.h2,supporting_tuples=(other,),prose_sentences=(c.render_atom_sentence(self.g.atoms[other]),),
                      typed_propositions=(c.proposition_from_atom(self.g.atoms[other],'OTHER'),))
        wrong=c.populate_claim_attestation(wrong,self.g.atoms,self.g.arm_aliases)
        recs=[self.clin,self.h1,wrong,self.h4]
        self.assertFalse(c.verify_ceg_package(*args,recs,section_digests=lock)['passed'])
        # A fresh self-issued lock does not certify the author's evidence choice.
        self.assertEqual(self.checked(wrong).promotion_decision,'HOLD_FOR_PROSPECTIVE_FALSIFIER')
    def test_full_panel(self):
        t='R1_0202:O7'
        a=self.g.atoms[t]
        self.assertEqual(sum(map(len,self.g.study_variables.values())),22)
        ids=self.g.raw_mentioned_arms_by_tuple[t]
        self.assertEqual(len(ids),4)
        for i in range(3):
            arms=a.contrast.comparator_arms
            cut=replace(a,contrast=replace(a.contrast,comparator_arms=arms[:i]+arms[i+1:]))
            with self.assertRaisesRegex(ValueError,'MULTI_ARM_TRUNCATION'):
                cut.validate(set(ids),ids)
