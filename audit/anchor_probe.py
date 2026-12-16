"""A within-harness sensitivity test, intentionally perturbing only the tuple tags."""
from dataclasses import replace
from pathlib import Path
import json, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import ceg_real_text_evaluation as rt
g,*_=rt.build_real_text_corpus()
cases=rt.build_track_a_verbatim_cases()
scores=rt.evaluate_track_a(g,cases)
accepted=[s for s,v in zip(cases,scores['per_sentence'],strict=True) if v['anchored_verdicts']['V3_full_ceg']]
z={}
for s in accepted:
    trials=[replace(s,sentence_id=s.sentence_id+'-'+t,true_tuples=(t,)) for t in g.atoms]
    scores=rt.evaluate_track_a(g,trials)
    passing=[q['true_tuples'][0] for q in scores['per_sentence'] if q['anchored_verdicts']['V3_full_ceg']]
    other=[t for t in g.atoms if g.atoms[t].study_id!=s.study_id]
    z[s.sentence_id]=dict(original=s.true_tuples,passed=passing,other_publication_n=len(other),other_publication_passed=len(set(passing)&set(other)))
print(json.dumps(dict(accepted=z,n_other_publication=sum(s['other_publication_n'] for s in z.values()),accepted_other_publication=sum(s['other_publication_passed'] for s in z.values())),indent=2))
