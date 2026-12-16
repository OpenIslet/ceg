"""Check the current local files without sibling archives or environment overrides."""
import json,unittest
from pathlib import Path
D=Path(__file__).resolve().parents[1]
class ReviewResults(unittest.TestCase):
    def test_bibliography(self):
        refs=json.loads((D/'audit/BIBLIOGRAPHY-PRIMARY-LEDGER.json').read_text())
        self.assertEqual([int(x['ref_num'])for x in refs['references']],list(range(1,55)))
        self.assertEqual(refs['references'][-1]['pmid'],'26400368')
        self.assertIn('[54, Table 3]',(D/refs['manuscript']).read_text())
    def test_revised_results(self):
        text=(D/'CEG-JOURNAL-MANUSCRIPT-V3.9.md').read_text()
        syn=json.loads((D/'benchmark_results_v3.9.json').read_text())
        real=json.loads((D/'real_text_results_v3.9.json').read_text())
        self.assertEqual((syn['reference_version'],real['reference_version']),('3.9','3.9'))
        vals={k:v['V3_full_ceg'] for k,v in syn['overall_summary'].items()}
        sums=lambda col:sum(v[col] for v in vals.values())
        self.assertEqual(sums('valid_total')+sums('adversarial_total'),syn['total_cases'])
        self.assertIn(f"accepted {sums('valid_accepted')} of {sums('valid_total')} designated valid cases and rejected {sums('adversarial_rejected'):,} of {sums('adversarial_total'):,} adversarial cases",text)
        res=vals['residual']
        self.assertIn(f"accepted {res['adversarial_total']-res['adversarial_rejected']} of {res['adversarial_total']} adversarial cases",text)
        a=real['track_a_verbatim_prose'];b=real['track_b_grounded_synthesis']
        a1=a['source_anchored_summary']['V3_full_ceg'];b1=b['overall_summary']['V3_full_ceg']
        self.assertIn(f"accepted {a1['accepted']} of {a['total_verbatim_sentences']} source-anchored sentences",text)
        self.assertIn(f"accepted {b1['valid_accepted']} of {b1['valid_total']} valid controls and rejected {b1['adversarial_rejected']} of {b1['adversarial_total']} adversarial controls",text)
        self.assertIn(f"These {b['total_cases']} cases",text)
