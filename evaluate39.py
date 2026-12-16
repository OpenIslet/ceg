"""Paired development and boundary tests. No source or clinical qualification."""
import csv
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import ceg_reference as ref
import ceg_synthetic_benchmark as bench

HERE = Path(__file__).resolve().parent


def need(ok, label):
    if not ok:
        raise RuntimeError(label)


def codes(errors):
    need(not any('unreadable content' in x or 'MALFORMED' in x for x in errors), errors)
    return [x.split(':')[0].split()[0] for x in errors]


def package(g, state, record):
    signed = ref.populate_claim_attestation(record, g.atoms, g.arm_aliases)
    args = g, state, state, [], [signed]
    return args, ref.compute_ceg_section_digests(*args)


def verify(args, manifest):
    result = ref.verify_ceg_package(*args, section_digests=manifest)
    need(result['section_digests_checked'] and len(manifest)==6, 'incomplete package')
    codes(result['record_reports'][0].violations)
    if ref.REFERENCE_VERSION == '3.9':
        item = result['decision_evidence']
        need(result['passed']==(item is not None), 'projection on a failed package')
        if item:
            need(ref.sha256_canonical(item['view'])==item['sha256'], 'view hash')
            view = json.dumps(item['view'], ensure_ascii=False)
            need(all(s not in view for s in args[4][0].prose_sentences), 'commentary in evidence')
    return result


def residual(cases):
    out, totals = [], Counter()
    templates = set()
    for case in cases:
        g, rec = case.graph, case.record
        templates.add((case.stratum,case.template))
        need(not rec.requests_direct_quantitative_promotion and not rec.typed_propositions
             and rec.polarity=='SCOPING_QUALIFICATION' and not rec.counterevidence_tuples, case.case_id)
        atoms = [g.atoms[t] for t in rec.supporting_tuples]
        props = tuple(ref.proposition_from_atom(a, f'P{i}') for i,a in enumerate(atoms))
        typed = replace(rec, typed_propositions=props)
        clean = replace(typed, prose_sentences=tuple(map(ref.render_atom_sentence, atoms)))
        original = g.verify_synthesis_record(rec)
        reasons = codes(original.violations)
        checked = g.verify_synthesis_record(typed)
        need(codes(checked.violations)==reasons and original.passed_all_invariants==checked.passed_all_invariants,
             case.case_id)
        need(g.verify_synthesis_record(clean).passed_all_invariants, ('generated scope', case.case_id))
        # Hold all other fields fixed. Both alternatives get fresh attestations.
        state = ref.settled_corpus_from_graph(g, 'synthetic')
        def request(record):
            return package(g,state,replace(record, polarity='SUPPORTS', requests_direct_quantitative_promotion=True))
        bad, fresh = request(typed)
        good, prior = request(clean)
        adverse = verify(bad,fresh)
        control = verify(good,prior)
        locked = verify(bad,prior)
        need(not locked['passed'] and any('DIGEST_LOCK_MISMATCH' in v for v in locked['violations']), case.case_id)
        need(not adverse['passed'] or control['passed'], case.case_id)
        if control['passed']:
            need(control['record_reports'][0].promotion_decision=='PROMOTE_QUANTITATIVE_PARAMETER',case.case_id)
        out.append(dict(id=case.case_id,template=case.template,scope_reasons=reasons,
                        request_reasons=codes(adverse['record_reports'][0].violations),
                        rendered_request_reasons=codes(control['record_reports'][0].violations)))
        totals.update(dict(original_missed=int(original.passed_all_invariants),typed_missed=int(checked.passed_all_invariants),
                           generated_scope_pass=1,requested_misleading_pass=int(adverse['passed']),
                           requested_rendered_pass=int(control['passed']),old_lock_pass=int(locked['passed'])))
    need(len(out)==len({r['id'] for r in out})==240 and len(templates)==12, 'residual coverage')
    return dict(totals=totals, cases=out)


def pairs(base, path):
    g = base.graph
    state = ref.settled_corpus_from_graph(g,'synthetic')
    results = []
    with path.open(encoding='utf8') as f:
        for i,row in enumerate(csv.DictReader(f,delimiter='\t'),1):
            key = row['tuple']
            obs = g.atoms[key]
            pair = dict(id=i, family=row['family'])
            for kind in ('accurate','misleading'):
                claim = 'In '+key+' '+row[kind]
                r = replace(base.record, record_id=f'CONTROL-{i}',supporting_tuples=(key,),
                            prose_sentences=(claim,), typed_propositions=(ref.proposition_from_atom(obs,'P'),))
                result = verify(*package(g,state,r))
                pair[kind] = dict(passed=result['passed'],reasons=codes(result['record_reports'][0].violations))
            results.append(pair)
    return dict(pairs=len(results),accurate_accepted=sum(x['accurate']['passed'] for x in results),
                misleading_accepted=sum(x['misleading']['passed'] for x in results), details=results)


def run(examples):
    cases = bench._residual_cases()
    return dict(reference_version=ref.REFERENCE_VERSION, release_authorized=False,
                residual=residual(cases),
                development=pairs(cases[0],examples/'meaning_pairs.tsv'),
                boundary=pairs(cases[0],examples/'boundary_pairs.tsv'))


if __name__=='__main__':
    z = run(HERE/'examples')
    print(z['residual']['totals'])
    for k in ('development','boundary'):
        print(k, {n:v for n,v in z[k].items() if n!='details'})
    (HERE/'evaluation39.json').write_text(json.dumps(z,sort_keys=True,indent=2)+'\n')
