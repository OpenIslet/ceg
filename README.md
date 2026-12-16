# Context–Evidence Graph (CEG) v3.9

[Read the paper](CEG-JOURNAL-MANUSCRIPT-V3.9.pdf) · [Manuscript source](CEG-JOURNAL-MANUSCRIPT-V3.9.md) · [Reference verifier](ceg_reference.py) · [PDF build](publication/README.md)

A Context–Evidence Graph records what a study measured, the population it studied and the conditions under which each finding applies. The verifier checks a proposed synthesis against those records. It can reject a numerical claim when the target population or follow-up changes. It cannot establish that the supplied records accurately represent their sources.

[Practical guide](HOW-TO-USE-CEG.md) · [Plain-English overview](https://openislet.org/ceg) · [Stable PDF link](context-evidence-graph.pdf)

## What the tests show

| Evaluation | Result under the full verifier |
| --- | --- |
| [Synthetic benchmark](benchmark_results_v3.9.json) | Accepted 310 of 410 designated valid cases and rejected all 1,521 challenges. The 240 residual cases are part of those challenges. |
| [Twelve-study evaluation](real_text_results_v3.9.json) | Accepted 5 of 36 tagged abstract sentences. Of 28 designated positive structured controls, 25 passed. All 64 adverse controls failed. |
| [Transfer and export checks](audit/export_probes.json) | Matching readout and follow-up categories blocked two unjustified transfers. None of the 28 designated positive controls qualified for evidence export. |
| [Wording tests](evaluation39.json) and [additional pairs](audit/final-pairs.json) | Accepted 35 of 36 positive sentences, then 11 of 12. All 48 misleading alternatives failed. |

These cases were available during development. The results measure performance on familiar examples. They do not estimate performance on new language or clinical populations. The abstract evaluation marks 29 assumed source checks with `[ASSUMED FOR BENCHMARK]`. This convention blocks export of those examples. It cannot detect a false declaration in an unrelated input.

Section 6.8 reports the current evaluation. Tables 2–9b and Figure 3 report v3.3 results. The synthetic benchmark keeps its original template identifier. Check `reference_version` for the software version. Table 10 describes a historical snapshot. Two original masters and the correction ledger were unavailable for a fresh replay. A subset of historical checks remains available below. Historical source documents are outside this package.

## Inspect a decision

Use Python 3.12.12 from the project root. This synthetic example needs only the Python standard library.

```sh
export PYTHONDONTWRITEBYTECODE=1
python3 -B ceg_reference.py verify examples/pinned_example.json --evidence-only \
  --expected-sha256 894cfa1faaa4852aa2ce6efea3a826d082f6d5d81aaa3106e7429105540f269b
```

The digest above identifies the [example](examples/pinned_example.json). For other inputs obtain the expected digest from a separately trusted source. Export requires all six section locks, matching claim attestations, strict verification and observations free of review flags. Discard output on any nonzero exit. The Python entry point is `export_decision_evidence(path, expected_sha256=...)`.

Keep the complete `ceg-evidence-view-2` object, including counterevidence, recorded polarity, source contexts and simulation flags. A display line omits statistical annotations and other context. Check the full record and original sources before interpreting a time point, denominator, effect scale or p-value. A missing comparator measurement blocks export when explicitly marked as missing. Some contrasts do not have a separate comparator statistic.

Omit `--evidence-only` for diagnostics. A passing result describes the supplied structure. Its preview can contain review flags. Anyone able to edit the inputs can also recompute their digests. Free commentary remains outside the checked display. Neither mode confers clinical authority or permission to redistribute source material.

## Reproduce the v3.9 results

The [reproduction script](reproduce.py) checks file digests, copies listed inputs into fresh temporary directories and regenerates four main and five supplementary results. It runs all 122 tests with normal Python and again with optimisation. It uses the standard library and makes no network requests.

```sh
export PYTHONDONTWRITEBYTECODE=1
shasum -a 256 -c SHA256SUMS
python3 -B reproduce.py
```

For a trusted integrity check, first compare the digest of [SHA256SUMS](SHA256SUMS) with an independently obtained value. On systems with GNU coreutils, use `sha256sum -c SHA256SUMS`. With the [publication tools](publication/README.md) installed, run `python3 -B reproduce.py --pdf` to compare the regenerated Typst source and both PDF files as well.

The [worked examples](domain_vignettes.py), [synthetic benchmark](ceg_synthetic_benchmark.py), [abstract evaluation](ceg_real_text_evaluation.py) and [pair evaluation](evaluate39.py) accompany the [tests](tests/). Supplementary checks cover [tag substitutions](audit/anchor_probe.json), [recomputed attestations](audit/negative_replay.json) and [changes to source flags](audit/sensitivity.json). The [bibliography ledger](audit/BIBLIOGRAPHY-PRIMARY-LEDGER.json) lists the 54 references.

## Historical v3.3 materials

Read the [v3.3 PDF](CEG-JOURNAL-MANUSCRIPT-V3.3.pdf) and [Markdown](CEG-JOURNAL-MANUSCRIPT-V3.3.md), or browse the [complete release at its original commit](https://github.com/OpenIslet/ceg/tree/d5f6dbd15cf02f2b09f465ae662ac2e900b43df8). The [historical evaluation files](archive/v3.3/) support the retained [type 1 diabetes checks](t1d/README.md) and the old figure generator. The unversioned PDF and result files at the project root refer to v3.9.

## Citation

agent-kev (2026). *Context–Evidence Graph (CEG): In-Context Multi-Study Scientific Synthesis with Large Language Models*. Version 3.9. [OpenIslet](https://openislet.org/ceg).

## Licence notices

See [LICENSE](LICENSE) and [LICENSE-DATA](LICENSE-DATA) for the supplied licence texts and scope. Third-party quotations and bibliographic metadata retain their upstream terms.
