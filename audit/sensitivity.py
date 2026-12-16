"""Run in paper/ with python3.12 -B. Sensitivity tests modify in-memory data only."""
from dataclasses import replace
from pathlib import Path
from collections import Counter
import json, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import ceg_real_text_evaluation as rt, ceg_reference as ref, ceg_synthetic_benchmark as sb, evaluate39 as pair
g,d0,dm,events=rt.build_real_text_corpus()
cb=rt.build_track_b_cases(g)
direct=[c for c in cb if c.record.requests_direct_quantitative_promotion and not c.is_adversarial]
def check(graph,d0,dm,edits,rec):
    signed=ref.populate_claim_attestation(rec,graph.atoms,graph.arm_aliases)
    a=graph,d0,dm,edits,[signed]
    rep=ref.verify_ceg_package(*a,section_digests=ref.compute_ceg_section_digests(*a))
    return dict(passed=rep['passed'],notes=rep['violations'])
baseline={c.case_id:check(g,d0,dm,events,c.record) for c in direct}
import copy
g2=replace(g,atoms={k:replace(a,provenance=replace(a.provenance,primary_pdf_verified=False)) for k,a in g.atoms.items()})
start=copy.deepcopy(d0)
for study in start['studies']:
    for v in study['outcomes']:
        v['primary_pdf_verified']=False
end,events2=rt._make_patch_ledger(start,[(e.event_id,e.study_id,e.json_pointer,e.new_value,e.rationale) for e in events])
sensitive={c.case_id:check(g2,start,end,events2,c.record) for c in direct}
result={'primary_flag_sensitivity':{'baseline':baseline,'flags_unset':sensitive,'changed_atoms':sum(a.provenance.primary_pdf_verified for a in g.atoms.values())}}
t=sb._residual_cases()[0]
z=t.graph
key='C900:O1'
typed=ref.proposition_from_atom(z.atoms[key],'P')
state=ref.settled_corpus_from_graph(z,'synthetic')
def probe(text,direct=False):
    rec=replace(t.record,record_id='CONTROL-9',supporting_tuples=(key,),prose_sentences=('In '+key+' '+text,),typed_propositions=(typed,),polarity='SUPPORTS' if direct else 'SCOPING_QUALIFICATION',requests_direct_quantitative_promotion=direct)
    return check(z,state,state,[],rec)
result['level_change_pair']={text:{k:probe(text,direct) for k,direct in [('scope',False),('direct',True)]}
        for text in ('At week 12 the level was -25.5 mL.','At week 12 the change was -25.5 mL.','At week 12 forced vital capacity was -25.5 mL.','At week 12 the change in forced vital capacity was -25.5 mL.')}
all_cases=sb.generate_benchmark_cases()
result['P6_P7']={template:dict(count=len(cases),accepted=sum(sb.evaluate_v3_full_ceg(c) for c in cases)) for template in ('dispersion_not_in_atom','contextual_numeral_not_in_atom','negation_scoped_to_other_noun','trailing_benign_negation','trial_design_idiom') if (cases:=[c for c in all_cases if c.template==template])}
result['arithmetic']={'ascend_relative_increase_pct':round(100*(63/278/(27/277)-1),1),'ascend_absolute_points':round(100*(63/278-27/277),1),'nyha_pct':[round(100*347/2316,1),round(100*289/2302,1)]}
print(json.dumps(result,sort_keys=True,indent=2))
