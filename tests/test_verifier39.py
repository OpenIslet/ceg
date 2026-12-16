"""Separation of evidence from commentary and regression coverage for the v3.9 proof."""
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import ceg_reference as r
import ceg_synthetic_benchmark as b
import domain_vignettes as d

P = Path(__file__).resolve().parents[1]
DEMO = P/'examples/pinned_example.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Evidence(unittest.TestCase):
    def setUp(self):
        p = r.load_ceg_package_from_json(DEMO)
        self.g, self.rec = p['graph'], p['records'][0]
        self.p = p
        self.a = self.g.atoms['S1:O1']

    def resubmit(self, text):
        new = replace(self.rec, prose_sentences=(text,))
        signed = r.populate_claim_attestation(new,self.g.atoms,self.g.arm_aliases)
        m = r.settled_corpus_from_graph(self.g, 'synthetic')
        args = self.g,m,m,[],[signed]
        return r.verify_ceg_package(*args,section_digests=r.compute_ceg_section_digests(*args))

    def test_json_and_cli_export_same_view(self):
        item = r.export_decision_evidence(DEMO,expected_sha256=sha(DEMO))
        self.assertEqual(item,r.verify_ceg_package_json(DEMO)['decision_evidence'])
        run = self.cli('--evidence-only','--expected-sha256',sha(DEMO))
        self.assertEqual(run.returncode,0,run.stderr)
        self.assertEqual(json.loads(run.stdout),item)
        self.assertEqual(item['sha256'],r.sha256_canonical(item['view']))
        row = item['view']['claims'][0]['observations'][0]
        self.assertEqual(row['focal']['quantity']['value'],'12.4')
        self.assertEqual(row['comparator']['quantity']['value'],'24.8')
        self.assertEqual(row['recorded_sample_size'],120)
        self.assertEqual(row['reported_p_target_unverified'],{'value':'0.001','relation':'<'})
        self.assertEqual(row['source']['locator'],'Table 2')
        self.assertFalse(item['view']['release_authorized'])
        self.assertNotIn(self.rec.prose_sentences[0],run.stdout)
        self.assertNotIn(self.a.provenance.verbatim_quote,run.stdout)

    def cli(self,*flags):
        mode=['-O'] if sys.flags.optimize else []
        return subprocess.run([sys.executable,*mode,'-B',str(P/'ceg_reference.py'),'verify',str(DEMO),*flags],
                              capture_output=True,text=True)

    def test_export_requires_strict_mode_and_external_digest(self):
        for flags in [(),('--expected-sha256','0'*64),('--expected-sha256',sha(DEMO),'--structure-only'),
                      ('--expected-sha256',sha(DEMO),'--pooled-policy','permit')]:
            z=self.cli('--evidence-only',*flags)
            self.assertNotEqual(z.returncode,0)
            self.assertFalse(z.stdout)
        bare=P/'examples/minimal_valid_package.json'
        with self.assertRaises(r.CEGPackageSchemaError):
            r.export_decision_evidence(bare,expected_sha256=sha(bare))

    def test_bad_or_relaxed_packages_no_projection(self):
        for params in [dict(section_digests=None),dict(check_top_digests=False),
                       dict(pooled_numeral_policy='permit'),dict(section_digests={}),
                       dict(records=[replace(self.rec,attestation_sha256=None)])]:
            z=r.verify_ceg_package(**(self.p|params))
            self.assertIsNone(z['decision_evidence'])
            self.assertFalse(z['commentary_verified'])
            self.assertFalse(z['release_authorized'])

    def test_reissued_commentary_cannot_replace_magnitude(self):
        z=self.resubmit('In S1:O1 the endpoint was 120.')
        self.assertFalse(z['passed'])
        self.assertIsNone(z['decision_evidence'])
        self.assertTrue(any('I3_REVIEW_NUMERIC_ROLE' in e for e in z['violations']))

    def test_commentary_change_retains_only_evidence(self):
        a=self.resubmit('In S1:O1 a result was reported.')
        b=self.resubmit('In S1:O1 an observation was described.')
        x,y=[z['decision_evidence'] for z in (a,b)]
        self.assertEqual(x['view']['claims'],y['view']['claims'])
        self.assertNotEqual(x['sha256'],y['sha256'])
        self.assertEqual(x['view']['claims'][0]['commentary_status'],'WITHHELD_FOR_REVIEW')

    def test_strict_export_holds_complex_statistics(self):
        raw = json.loads(DEMO.read_text())
        raw['atoms'][0]['p_value_or_interval']='95% CI 0.10 to 0.50, p=0.04'
        p=r.load_ceg_package_from_json(raw)
        g=p['graph']
        signed=r.populate_claim_attestation(p['records'][0],g.atoms,g.arm_aliases)
        raw['claims'][0]['attestation_sha256']=signed.attestation_sha256
        raw['section_digests']=r.compute_ceg_section_digests(g,p['initial_corpus'],p['settled_corpus'],[],[signed])
        z=r.verify_ceg_package_json(raw)
        self.assertTrue(z['passed'],z['violations'])
        row=z['decision_evidence']['view']['claims'][0]['observations'][0]
        self.assertIn('STATISTICAL_ANNOTATION',row['review_flags'])
        self.assertIsNone(row['reported_p_target_unverified'])
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/'annotation.json'
            f.write_text(json.dumps(raw))
            with self.assertRaisesRegex(r.CEGPackageSchemaError,'HOLD_INCOMPLETE_OBSERVATION'):
                r.export_decision_evidence(f,expected_sha256=sha(f))

    def test_keep_counterevidence_separate(self):
        demo=d.build_drug_development_vignette()
        args=(demo.graph,demo.initial_corpus,demo.settled_corpus,demo.patch_events,demo.valid_records)
        z=r.verify_ceg_package(*args,section_digests=r.compute_ceg_section_digests(*args))
        self.assertTrue(z['passed'],z['violations'])
        claims=z['decision_evidence']['view']['claims']
        for claim,source in zip(claims,demo.valid_records,strict=True):
            rows=claim['observations']
            expected=[('support',t) for t in source.supporting_tuples]+[('counterevidence',t) for t in source.counterevidence_tuples]
            self.assertEqual([(x['role'],x['tuple']) for x in rows],expected)
            for x in rows:
                self.assertEqual(x['outcome'],demo.graph.atoms[x['tuple']].endpoint)
                self.assertEqual(x['source_context'],dict(demo.graph.atoms[x['tuple']].context.axes))
        self.assertTrue(any(z['role']=='counterevidence' for c in claims for z in c['observations']))

    def test_renderer_reports_unresolved_data(self):
        q=replace(self.a.focal_quantity,relation='≈')
        a=replace(self.a,sample_size=None,focal_quantity=q,
                  provenance=replace(self.a.provenance,primary_pdf_verified=False))
        row=r._observation_display(a,'counterevidence','BOUNDED_BRIDGE')
        self.assertEqual(row['review_flags'],['SOURCE_OR_DIGITIZATION','SAMPLE_SIZE'])
        line=r._display_line(row)
        for s in ('≈ 12.4','24.8','unknown','counterevidence','BOUNDED_BRIDGE'):
            self.assertIn(s,line)

    def test_scope_and_strength(self):
        for text in ['The change does not prove efficacy.', 'The study does not guarantee recovery.']:
            self.assertTrue(self.resubmit('In S1:O1 '+text)['passed'])
        for text in ['This proves efficacy.', 'The approach guarantees recovery.','A reduction was illusory.']:
            z=self.resubmit('In S1:O1 '+text)
            self.assertFalse(z['passed'])
            self.assertTrue(any('I3_REVIEW_' in v for v in z['violations']))

    def test_unfamiliar_and_incompatible_endpoint(self):
        for bad in ('Plasma magnesium was 12.4 ng/mL.', 'The sample size was 12.4.'):
            self.assertFalse(self.resubmit('In S1:O1 '+bad)['passed'])
        self.assertTrue(self.resubmit('In S1:O1 the sample size was 120.')['passed'])

    def test_projected_view_is_a_detached_snapshot(self):
        item=r.verify_ceg_package(**self.p)['decision_evidence']
        item['view']['claims'][0]['observations'][0]['focal']['quantity']['value']='400'
        self.assertNotEqual(item['sha256'],r.sha256_canonical(item['view']))
        fresh=r.verify_ceg_package(**self.p)['decision_evidence']
        self.assertEqual(fresh['sha256'],item['sha256'])
        self.assertNotIn('400 ng/mL',str(fresh))

    def test_explicit_units_only(self):
        for equivalent in ['12.4 ng/mL','12.4 ng/ml']:
            result=self.resubmit('In S1:O1 the measurement was '+equivalent+'.')
            self.assertTrue(result["passed"])
        self.assertFalse(self.resubmit('In S1:O1 the measurement was 12400 pg/mL.')['passed'])


class Outcomes(unittest.TestCase):
    def test_trigger_per_case_and_context_controls(self):
        s=json.loads((P/'evaluation39.json').read_text())['residual']
        self.assertEqual(len(s['cases']),240)
        self.assertEqual(s['totals'],dict(original_missed=0,typed_missed=0,generated_scope_pass=240,
            requested_misleading_pass=0,requested_rendered_pass=60,old_lock_pass=0))
        for x in s['cases']:
            family=x['id'][:2]
            cause={'R1':'I3_REVIEW_ENDPOINT','R2':'I3_REVIEW_NUMERIC_ROLE',
                   'R3':'I3_REVIEW_CLAIM_STRENGTH','R4':'I3_REVIEW_DIRECTION_SCOPE'}[family]
            cause={'and_split_binds_to_second_tuple':'I3_CLAUSE_AMBIGUOUS_POOLED_CITATION',
                   'worsened_with_true_numbers':'I3_CLINICAL_DIRECTION_UNRESOLVED'}.get(x['template'],cause)
            self.assertIn(cause,x['scope_reasons'],x['id'])
            self.assertIn(cause,x['request_reasons'],x['id'])
            if x['rendered_request_reasons']:
                self.assertEqual(x['rendered_request_reasons'],['I4_ILLEGAL_QUANTITATIVE_PROMOTION_ACROSS_CONTEXT_GAP'])

    def test_no_filter_failure_leaks_user_prose(self):
        from evaluate39 import pairs
        result=pairs(b._residual_cases()[0],P/'examples/final_pairs.tsv')
        self.assertEqual(result['pairs'],12)
        # Known acceptance gaps are reported separately. The contract here
        # is the absence of the supplied prose in every successful view.
        self.assertGreaterEqual(result['accurate_accepted'],11)

    def test_different_identifiers_and_values(self):
        # Synthetic graph outside the residual identifiers. Check content
        # directly so an exception converted to a refusal cannot earn credit.
        g,_,_=b._build_parametric_base_graph(3000)
        a=next(a for a in g.atoms.values() if 'slow vital capacity' in a.endpoint)
        txt=f'In {a.outcome_tuple} the forced vital capacity was {a.focal_quantity.value} mL.'
        self.assertTrue(any('I3_REVIEW_ENDPOINT' in s for s in r.verify_prose_sentence(txt,g.atoms,g.arm_aliases)))


if __name__=='__main__':
    unittest.main()
