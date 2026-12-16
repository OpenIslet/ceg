"""Regression cases for the adjudicated version. No network or publication."""
from dataclasses import replace
import unittest
import ceg_reference as c
import ceg_real_text_evaluation as e
import domain_vignettes as d

class Rebuild(unittest.TestCase):
    def test_ascend_language(self):
        graph,a,b,events=e.build_real_text_corpus()
        case=next(x for x in e.build_track_b_cases(graph) if x.case_id=='TB-VAL-02')
        text=case.record.prose_sentences[0]
        def check(s,expected):
            rec=replace(case.record,prose_sentences=(s,))
            result,why=e._eval_track_b_case(replace(case,record=rec),graph,a,b,events,c.ledger_sha256(events))
            self.assertEqual(result['V3_full_ceg'],expected,(s,why))
            self.assertEqual(graph.verify_synthesis_record(rec).promotion_decision=='PROMOTE_QUANTITATIVE_PARAMETER',expected,s)
        check(text,True)
        for source,bad,to,opp in [
            ('47.9% relative reduction','reduction to 47.9%','reduction of 47.9 percentage points','relative increase of 47.9%'),
            ('132.5% relative increase','increase to 132.5%','increase of 132.5 percentage points','relative reduction of 132.5%')]:
            self.assertEqual(text.count(source),1)
            for word in (bad,to,opp):
                with self.subTest(phrase=word): check(text.replace(source,word),False)
    def test_participant_percentage(self):
        g=e.build_real_text_corpus()[0]
        a=g.atoms['R101:O3']
        def test(v):
            q=replace(a,focal_quantity=replace(a.focal_quantity,value=v))
            q.validate(g.study_variables[a.study_id],g.raw_mentioned_arms_by_tuple[a.outcome_tuple])
        for v in ['0','100']:test(v)
        for v in ['132.5','-47.9']:
            with self.assertRaises(ValueError):test(v)
    def test_private_vignette(self):
        b=d.build_t1d_vignette();args=(b.graph,b.initial_corpus,b.settled_corpus,b.patch_events,b.valid_records)
        locks=c.compute_ceg_section_digests(*args)
        self.assertEqual(len(locks),6)
        passed=c.verify_ceg_package(*args,section_digests=locks)
        self.assertTrue(passed['passed'],passed['violations'])
        self.assertEqual([r.promotion_decision for r in passed['record_reports']],
                         ['QUALITATIVE_SCOPING_ONLY']*2+['HOLD_FOR_PROSPECTIVE_FALSIFIER','QUALITATIVE_SCOPING_ONLY'])
        self.assertEqual(passed['record_reports'][0].transfer_classes['R1_0116:O1'],'INADMISSIBLE_TRANSFER')
        self.assertFalse(any('H5-' in r.record_id for r in b.valid_records))
        for name,r,code in b.invalid_probe_records:
            self.assertIn(code,str(b.graph.verify_synthesis_record(r).violations),name)
        del locks['graph_sha256']
        blocked=c.verify_ceg_package(*args,section_digests=locks)
        self.assertFalse(blocked['passed'])
        self.assertTrue(all(r.promotion_decision=='REJECT_INADMISSIBLE_OR_INVALID' for r in blocked['record_reports']))
    def test_study_population(self):
        graph=e.build_real_text_corpus()[0]
        for key,n in {'R103:O1':72,'R103:O2':73,'R201:O1':8399,'R201:O2':8399,'R201:O3':8399,'R202:O1':4796,'R202:O3':4796}.items():
            self.assertEqual(graph.atoms[key].sample_size,n,key)
        for key in ['R102:O1','R102:O2']:
            self.assertEqual(graph.atoms[key].statistic_kind,'relative_proportion_change')


    def test_endpoint_symbols_and_exception(self):
        norm=c.normalize_endpoint_name
        self.assertEqual(norm('Vitamin D concentration'),norm('vitamin d concentration'))
        self.assertEqual(norm('Vitamin   D'),norm('vitamin   d'))
        self.assertNotEqual(norm('5 mM/s uptake'),norm('5 mm/s uptake'))
        self.assertEqual(norm('D '*2048), ' '.join([norm('D')]*2048))
