"""A declared context isolates gate completeness from signature and provenance errors."""
import unittest,json
from dataclasses import replace
from pathlib import Path
import ceg_reference as c

class TransferContract(unittest.TestCase):
    def test_counter_axis_required_but_no_extra_numeric_source_gate(self):
        d=Path(__file__).resolve().parents[1]
        pkg=c.load_ceg_package_from_json(json.loads((d/'examples/minimal_valid_package.json').read_text()))
        g=pkg['graph']
        atom=g.atoms['S1:O1']
        key='S1:O2'
        counter=replace(atom,atom_id='ATOM:'+key,outcome_tuple=key,endpoint='Secondary endpoint',
                        context=c.ContextSignature({'system':'human_primary_dish'}))
        g.atoms[key]=counter
        g.raw_mentioned_arms_by_tuple[key]=counter.contrast.focal_arms+counter.contrast.comparator_arms
        g.outcome_contexts[key]=counter.context
        rec=replace(pkg['records'][0],counterevidence_tuples=(key,),polarity='CANDIDATE_UPGRADE',
                    requests_direct_quantitative_promotion=False)
        def check(r):
            r=c.populate_claim_attestation(r,g.atoms,g.arm_aliases)
            return g.verify_synthesis_record(r)
        self.assertEqual(g.verify_graph_integrity(),[])
        gate=c.ProspectiveFalsifierGate('COMPARE',(),('Active','Reference'),'Signal','Prespecified limit')
        denied=check(replace(rec,prospective_gate=gate))
        self.assertEqual(len(denied.violations),1,denied)
        self.assertIn('I4_INCOMPLETE_PROSPECTIVE_FALSIFIER_AXES',denied.violations[0])
        covered=check(replace(rec,prospective_gate=replace(gate,unresolved_context_axes=('system',))))
        self.assertEqual(covered.promotion_decision,'HOLD_FOR_PROSPECTIVE_FALSIFIER',covered)
        g.atoms[key]=replace(counter,context=atom.context,provenance=replace(counter.provenance,primary_pdf_verified=False))
        g.outcome_contexts[key]=atom.context
        self.assertEqual(g.verify_graph_integrity(),[])
        direct=check(replace(pkg['records'][0],counterevidence_tuples=(key,)))
        self.assertEqual(direct.promotion_decision,'PROMOTE_QUANTITATIVE_PARAMETER',direct)
