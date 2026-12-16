"""Replay Track B refusal controls with new author-side attestations and locks."""
import sys,json,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import ceg_real_text_evaluation as rt, ceg_reference as ref
g,d0,dm,edits=rt.build_real_text_corpus()
out={}
for c in rt.build_track_b_cases(g):
    if not c.is_adversarial: continue
    a,b=copy.deepcopy(d0),copy.deepcopy(dm)
    if c.tamper_kind=='tamper_settled_unit_um':
        b['studies'][3]['outcomes'][0]['unit']='um'
    elif c.tamper_kind=='tamper_atom_corpus_drift':
        for d in (a,b):
            d['studies'][10]['outcomes'][0]['focal_value']='92'
    elif c.tamper_kind:
        raise ValueError(c.tamper_kind)
    signed=ref.populate_claim_attestation(c.record,g.atoms,g.arm_aliases)
    args=g,a,b,edits,[signed]
    result=ref.verify_ceg_package(*args,section_digests=ref.compute_ceg_section_digests(*args))
    out[c.case_id]=dict(passed=result['passed'],reasons=list(result['violations']),decision_evidence_present=bool(result['decision_evidence']))
print(json.dumps(dict(cases=out,total=len(out),accepted=sum(x['passed'] for x in out.values()),views=sum(x['decision_evidence_present'] for x in out.values())),indent=2))
