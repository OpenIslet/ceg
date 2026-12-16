"""Paired source-consistent and adverse controls, outside benchmark counts."""
from dataclasses import replace
from pathlib import Path
import json,unittest
import ceg_reference as c
import domain_vignettes as d

root=Path(__file__).resolve().parents[1]
def evaluate(which,text):
    raw=c.load_ceg_package_from_json(json.loads((root/'examples/minimal_valid_package.json').read_text()))
    g=raw['graph']
    a=g.atoms['S1:O1']
    a=replace(a,sample_size=100,endpoint='Annual rate of decline in FVC',
              provenance=replace(a.provenance,verbatim_quote='Synthetic control'))
    if which.startswith('score'):
        a=replace(a,endpoint='Symptom score',polarity='unfavorable' if which=='score' else 'favorable',
                  focal_quantity=replace(a.comparator_quantity,unit_dimension='concentration'),
                  comparator_quantity=replace(a.focal_quantity,unit_dimension='concentration'))
    else:
        a=replace(a,focal_quantity=replace(a.focal_quantity,value='-114.7',unit='mL/year',unit_dimension='flow_decline'),
                  comparator_quantity=replace(a.comparator_quantity,value='-239.9',unit='mL/year',unit_dimension='flow_decline'))
    g.atoms={a.outcome_tuple:a}
    g.studies['S1']=a.context
    rec=replace(raw['records'][0],record_id='DIRECTION',polarity='SUPPORTS',
                requests_direct_quantitative_promotion=True,supporting_tuples=(a.outcome_tuple,),
                prose_sentences=(text,),typed_propositions=(c.proposition_from_atom(a,'P1'),))
    rec=c.populate_claim_attestation(rec,g.atoms,g.arm_aliases)
    dm=c.settled_corpus_from_graph(g,'control')
    args=g,dm,dm,(),[rec]
    return c.verify_ceg_package(*args,section_digests=c.compute_ceg_section_digests(*args))

def cases():
    cases=json.loads((root/'examples/direction_controls.json').read_text())
    for name,text in cases.items():
        yield name,'score' if name in ('T09','T10') else 'slope',text,True
    for name,base,old,new in [
        ('opposite-magnitude','T06','reduced','increased'),
        ('more-loss','T08','less','more'),
        ('denial','T06','reduced','did not reduce'),
        ('clinical-reversal','T11','less','more'),
        ('unqualified','T11','deteriorated less','deteriorated'),
        ('adjective','T11','deteriorated less','was worsening'),
        ('other-verb','T11','deteriorated less','was impaired'),
        ('escalation','T11','deteriorated less','was exacerbated'),
        ('opposite-score','T10','higher','lower'),
        ('negated-score','T09','worsened','never worsened')]:
        yield name,'score' if base in ('T09','T10') else 'slope',cases[base].replace(old,new),False
    yield 'wrong-polarity','score-reversed',cases['T09'],False

class DirectionScope(unittest.TestCase):
    def test_pairs(self):
        for name,which,text,expected in cases():
            with self.subTest(name=name):
                z=evaluate(which,text)
                self.assertTrue(z['section_digests_checked'])
                self.assertEqual(z['passed'],expected,z['violations'])
                r=z['record_reports'][0]
                self.assertEqual(r.passed_all_invariants,expected)
                self.assertEqual(r.promotion_decision=='PROMOTE_QUANTITATIVE_PARAMETER',expected)
    def test_scoping_is_not_a_gate(self):
        b=d.build_t1d_vignette()
        self.assertEqual(len(b.valid_records),4)
        for rec,expect in zip(b.valid_records,['QUALITATIVE_SCOPING_ONLY']*2+
                ['HOLD_FOR_PROSPECTIVE_FALSIFIER','QUALITATIVE_SCOPING_ONLY']):
            result=b.graph.verify_synthesis_record(rec)
            self.assertTrue(result.passed_all_invariants)
            self.assertEqual(result.promotion_decision,expect)
        self.assertEqual(rec.counterevidence_tuples,())
        self.assertIsNone(rec.prospective_gate)
        self.assertEqual(result.transfer_classes['R1_0202:O7'],'INADMISSIBLE_TRANSFER')
        bad=replace(rec,polarity='CANDIDATE_UPGRADE')
        bad=c.populate_claim_attestation(bad,b.graph.atoms,b.graph.arm_aliases)
        self.assertIn('I4_INADMISSIBLE_CONTEXT_TRANSFER',str(b.graph.verify_synthesis_record(bad).violations))


        # Remove a declared comparator in a fresh pairwise contrast without
        # touching the fixed roster. The discrepancy must survive re-binding.
        t='R1_0098:O8'
        a=b.graph.atoms[t]
        truncated=replace(a.contrast,comparator_arms=(),contrast_kind='single_arm')
        with self.assertRaisesRegex(ValueError,'MULTI_ARM_TRUNCATION_DETECTED'):
            truncated.validate(b.graph.study_variables[a.study_id],b.graph.raw_mentioned_arms_by_tuple[t])
