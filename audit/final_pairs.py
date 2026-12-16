"""New wording after rule development. Keep adverse acceptances in the report."""
import json, sys, hashlib
from pathlib import Path
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import evaluate39
import ceg_reference as r
import ceg_synthetic_benchmark as b

source=root/'examples/final_pairs.tsv'
result=evaluate39.pairs(b._residual_cases()[0],source)
result['pairs_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
result['code_sha256']=hashlib.sha256(Path(r.__file__).read_bytes()).hexdigest()
result['review']='same model, disclosed challenges reused in development, known graph'
print(json.dumps(result,indent=2,sort_keys=True))
