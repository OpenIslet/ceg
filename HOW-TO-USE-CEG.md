# Using Context–Evidence Graph v3.9

Use the [paper](context-evidence-graph.pdf) for the method and the [project overview](README.md) for its measured limits. Run these examples from the repository root. Python 3.12.12 and the standard library are sufficient.

## Inspect a claim

The [valid synthetic package](examples/minimal_valid_package.json) links a biomarker result to a treatment arm and a comparator. The [negative example](examples/minimal_invalid_package.json) requests a transfer across incompatible contexts. Try the two examples separately.

```sh
export PYTHONDONTWRITEBYTECODE=1
python3 -B ceg_reference.py verify examples/minimal_valid_package.json
python3 -B ceg_reference.py verify examples/minimal_invalid_package.json
```

The first command exits with status 0. The second intentionally exits with status 1 and reports `I4_INADMISSIBLE_CONTEXT_TRANSFER`. A malformed package or command can produce status 2. Run `python3 -B ceg_reference.py --help` for options.

A diagnostic decision applies to the supplied package. It does not establish that a study measured the stated endpoint or that its results apply to a patient. A passing example can still lack the external digest or section locks required for export. Review flags and free commentary require separate attention.

## Check what can be exported

The [pinned synthetic example](examples/pinned_example.json) includes all six section locks and claim attestations. The digest below applies to that file alone.

```sh
python3 -B ceg_reference.py verify examples/pinned_example.json --evidence-only \
  --expected-sha256 894cfa1faaa4852aa2ce6efea3a826d082f6d5d81aaa3106e7429105540f269b
```

For a real input obtain the expected digest independently. Discard output on any error. Keep the full record with each observation’s role, context, source, quantitative fields and review flags. A display line can omit essential details. A person able to edit the input can also recompute its internal digests.

## Construct and review a record

1. Identify a study, analysis population, time point and measured endpoint. Record the source location and the exact units. Check any quotations against the source and consider the applicable reuse terms.
2. Specify the contributing arms, comparator and sample sizes. Distinguish a level from a change, and a time-specific percentage from a whole-curve estimate. Keep unknown fields explicit.
3. Define what each context axis means. A partial order can leave two settings incomparable. A transfer that needs a bridge cannot support direct numerical use on its own.
4. Record both supporting and opposing observations. Test the proposed use against the target context, preserve the edit history and review the source interpretation separately. The verifier does not understand arbitrary prose.

See the [worked examples](domain_vignettes.py) for graph construction. The following commands run the synthetic examples and the diabetes vignette.

```sh
python3 -B domain_vignettes.py --domain both
python3 -B domain_vignettes.py --domain t1d_islet_replacement
```

## Use Python directly

```python
from ceg_reference import export_decision_evidence, verify_ceg_package_json

report = verify_ceg_package_json("examples/minimal_valid_package.json")
print(report["passed"], report["claim_decisions"])
evidence = export_decision_evidence(
    "examples/pinned_example.json",
    expected_sha256="894cfa1faaa4852aa2ce6efea3a826d082f6d5d81aaa3106e7429105540f269b",
)
print(evidence["sha256"], evidence["view"]["claims"])
```

## Reproduce the evaluation

Run `python3 -B reproduce.py` to compare the v3.9 results and run the tests twice in temporary directories. The [current size measurement](publication/record_size_v3.9.json) is 43,739 bytes for 34 observations. This is a byte count. Token consumption and reasoning quality depend on the model and task.

The historical [v3.3 guide](https://github.com/OpenIslet/ceg/blob/d5f6dbd15cf02f2b09f465ae662ac2e900b43df8/HOW-TO-USE-CEG.md) describes a different verifier. See the [snapshot notes](t1d/README.md) for what can still be checked offline.
