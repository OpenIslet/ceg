"""Run from paper/ with python3.12 -B. Uses temporary inputs."""
import hashlib, json, sys, tempfile
from pathlib import Path
from dataclasses import replace,asdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import ceg_reference as ref, ceg_real_text_evaluation as rt
g,start,end,events=rt.build_real_text_corpus()
base=dict(lattice=dict(axis_posets={k:{t:sorted(u) for t,u in v.dominates.items()} for k,v in g.lattice.axis_posets.items()},bridge_floor=dict(g.lattice.bridge_floor)),studies={k:dict(v.axes) for k,v in g.studies.items()},
          outcome_contexts={k:dict(v.axes) for k,v in g.outcome_contexts.items()},
          study_variables={k:sorted(v) for k,v in g.study_variables.items()},
          arm_aliases=dict(g.arm_aliases),raw_mentioned_arms_by_tuple=dict(g.raw_mentioned_arms_by_tuple),
          atoms={k:ref._atom_to_dict(a) for k,a in g.atoms.items()},
          initial_corpus=start,settled_corpus=end,patch_events=list(map(asdict,events)))
def experiment(records,detail=False):
    signed=[ref.populate_claim_attestation(r,g.atoms,g.arm_aliases) for r in records]
    locks=ref.compute_ceg_section_digests(g,start,end,events,signed)
    payload=ref.canonical_json_bytes(dict(base,claims=list(map(ref.record_to_envelope,signed)),section_digests=locks))
    digest=hashlib.sha256(payload).hexdigest()
    with tempfile.NamedTemporaryFile(suffix='.json') as f:
        f.write(payload)
        f.flush()
        z=ref.verify_ceg_package_json(f.name,expected_sha256=digest)
        result=dict(passed=z['passed'],file_sha256=digest)
        if not z['passed']:
            result['violations']=z['violations']
        try:
            view=ref.export_decision_evidence(f.name,expected_sha256=digest)
        except ref.CEGPackageSchemaError as exc:
            result.update(exported=False,error=str(exc))
        else:
            result.update(exported=True,view_sha256=view['sha256'])
            if detail:
                claim=view['view']['claims'][0]
                row=claim['observations'][0]
                result.update(target=claim['target_context'],decision=claim['structural_decision'],source=row['source_context'],display=row['display'],flags=row['review_flags'])
        return result
records={c.case_id:c.record for c in rt.build_track_b_cases(g) if not c.is_adversarial}
all_results={k:experiment([r]) for k,r in records.items()}
r=records['TB-VAL-09']
def swap(**kw):
    return replace(r,target_context=ref.ContextSignature({**r.target_context.axes,**kw}))
probes={'baseline':r,'short_followup':swap(followup_horizon='short_term_4_to_12w'),'potency':swap(readout_level='molecular_potency'),'population_control':swap(population_stratum='stage_ii_iiia_primary_efficacy_fas')}
print(json.dumps(dict(valid=all_results,as_one=experiment(list(records.values())), transfer={k:experiment([s],True) for k,s in probes.items()}, valid_exported=sum(t['exported'] for t in all_results.values()), direct_exported=sum(t['exported'] and records[k].requests_direct_quantitative_promotion for k,t in all_results.items())),sort_keys=True,indent=2))
