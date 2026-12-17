# Context–Evidence Graph (CEG)

A Context–Evidence Graph keeps the evidence behind a scientific claim connected to the groups, measurements and conditions that give it meaning. Researchers and language models can use these connections to compare studies, trace disagreements and check a proposed synthesis.

[Read the paper (PDF)](context-evidence-graph.pdf) · [Manuscript](manuscript.md) · [Illustrated overview](https://openislet.org/ceg) · [Practical guide](HOW-TO-USE-CEG.md) · [Search the evidence](https://openislet.org/ceg/library.html)

## Why context matters

In [one study of islet transplantation](https://pubmed.ncbi.nlm.nih.gov/22996144/), 19 of 23 participants had functioning grafts after three years. Ten of the 23 were independent of insulin. Both counts are correct. A summary that substitutes one for the other changes the clinical claim while citing the right paper.

A CEG records the outcome, population, comparator, time point and source together. It links each claim to the findings that support or challenge it. The reference verifier checks whether a proposed claim agrees with the supplied observations and whether the stated comparison is allowed. The scientific interpretation and the accuracy of the original extraction still need source review.

## Explore the OpenIslet graph

[Search the bibliography](https://openislet.org/ceg/library.html) by subject, title, PMID or DOI. [Inspect the example above](https://openislet.org/ceg/library.html#pmid=22996144) to see how two findings from the same people answer different questions.

The bibliography indexes 10,671 records. The [downloadable graph](https://raw.githubusercontent.com/openislet/openislet/main/data/extracted/context_evidence_graph.json) connects 2,878 documents to 18,776 outcome records. The core contains 1,289 documents with 14,458 outcomes. A further 1,589 reports provide 4,249 descriptive findings and 69 entries that retain the source while withholding the result. Several reports can describe the same participants.

Use [the counting script](corpus.py) with the graph download to reproduce Table 10. Use the example packages below to try the verifier. A full research graph and a verification package serve different purposes.

---

## Quickstart

Use Python 3.12. No external Python packages are required to run the reference verifier CLI, the worked examples, the synthetic benchmark or the PubMed abstract evaluation. Run the commands separately. The invalid example should exit with status `1`.

```bash
git clone https://github.com/openislet/ceg.git
cd ceg

# Verify a standalone JSON CEG package via the reference CLI
# Exit codes: 0 = passed, 1 = invariant violation(s), 2 = malformed JSON or schema error
PYTHONDONTWRITEBYTECODE=1 python3 -B ceg_reference.py verify examples/minimal_valid_package.json
PYTHONDONTWRITEBYTECODE=1 python3 -B ceg_reference.py verify examples/minimal_invalid_package.json

# Run the CLI and JSON-package unit tests
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests

# Run the synthetic worked examples (antifibrotic drug development & sport science)
PYTHONDONTWRITEBYTECODE=1 python3 -B domain_vignettes.py --domain both

# Run the type 1 diabetes worked example (8 publications, 10 findings)
PYTHONDONTWRITEBYTECODE=1 python3 -B domain_vignettes.py --domain t1d_islet_replacement

# Run the 1,931-case synthetic benchmark across 5 suites and 5 verification strategies
PYTHONDONTWRITEBYTECODE=1 python3 -B ceg_synthetic_benchmark.py

# Run the 12-study PubMed abstract evaluation (IPF, heart failure & thoracic oncology)
PYTHONDONTWRITEBYTECODE=1 python3 -B ceg_real_text_evaluation.py
```

The [synthetic benchmark results](benchmark_results.json) show that the full verifier rejected all 1,521 deliberately flawed cases and accepted 310 of 410 positive controls. The verifier rejected 100 positive controls, including examples with pooled citations or wording outside the recognised grammar. The flawed cases included 240 variations on 12 sentence patterns used during development. These counts cannot predict performance on unfamiliar wording.

The [PubMed abstract evaluation results](real_text_results.json) cover 34 findings and 128 cases from 12 studies. The verifier accepted 5 of 36 tagged sentences, only one of which compared numerical outcomes. For the 92 constructed cases, it accepted 25 of 28 positive controls and rejected all 64 flawed cases. The evaluation used simulated source checks. [None of the 28 positive controls qualified for evidence export](audit/export_probes.json).

Verify file integrity against the published SHA-256 digests.

```bash
shasum -a 256 -c SHA256SUMS
```

---

## A minimal verification package

Save the example below as `demo.json` and run `python3 ceg_reference.py verify demo.json` (or shorthand `python3 ceg_reference.py demo.json`). It matches [the bundled valid package](examples/minimal_valid_package.json). CEG uses a float-free subset of `RFC 8785` with non-integer measurements encoded as decimal strings.

The study and numbers are invented. The example sets `primary_pdf_verified` to `true` to exercise a rule. A passing decision describes the supplied record. Check the primary PDF before setting this flag on a real finding. This minimal package lacks the section digests required for evidence export.

```json
{
  "schema_version": "ceg-package-v1",
  "description": "Minimal valid standalone CEG package demonstrating direct clinical evidence promotion (DIRECT_MATCH -> PROMOTE_QUANTITATIVE_PARAMETER).",
  "corpus_id": "minimal_valid_demo",
  "lattice": {
    "axis_posets": {
      "system": {
        "cell_free_assay": ["cell_free_assay"],
        "cell_line_dish": ["cell_line_dish", "cell_free_assay"],
        "mouse_in_vivo": ["mouse_in_vivo", "cell_line_dish", "cell_free_assay"],
        "human_primary_dish": ["human_primary_dish", "cell_line_dish", "cell_free_assay"],
        "human_clinical": [
          "human_clinical",
          "mouse_in_vivo",
          "human_primary_dish",
          "cell_line_dish",
          "cell_free_assay"
        ]
      }
    },
    "bridge_floor": {
      "system": "cell_line_dish"
    }
  },
  "studies": {
    "S1": {
      "context": {
        "system": "human_clinical"
      },
      "variables": [
        "VAR:S1:drug_x",
        "VAR:S1:placebo"
      ],
      "arm_aliases": {
        "VAR:S1:drug_x": ["Drug X"],
        "VAR:S1:placebo": ["placebo"]
      }
    }
  },
  "atoms": [
    {
      "outcome_tuple": "S1:O1",
      "study_id": "S1",
      "endpoint": "Serum biomarker concentration",
      "context": {
        "system": "human_clinical"
      },
      "contrast": {
        "focal_arms": ["VAR:S1:drug_x"],
        "comparator_arms": ["VAR:S1:placebo"],
        "contrast_kind": "pairwise"
      },
      "focal_quantity": {
        "kind": "point_level",
        "relation": "=",
        "value": "12.4",
        "unit": "ng/mL",
        "unit_dimension": "mass_concentration"
      },
      "comparator_quantity": {
        "kind": "point_level",
        "relation": "=",
        "value": "24.8",
        "unit": "ng/mL",
        "unit_dimension": "mass_concentration"
      },
      "statistic_kind": "mean",
      "sample_size": 120,
      "p_value_or_interval": "p < 0.001",
      "polarity": "favorable",
      "provenance": {
        "document_id": "DEMO:S1",
        "section_pointer": "Table 2",
        "verbatim_quote": "Mean serum biomarker concentration was 12.4 ng/mL with Drug X versus 24.8 ng/mL with placebo (n = 120, p < 0.001).",
        "requires_figure_digitization": false,
        "primary_pdf_verified": true
      }
    }
  ],
  "claims": [
    {
      "record_id": "C1_DIRECT_CLINICAL",
      "polarity": "SUPPORTS",
      "target_context": {
        "system": "human_clinical"
      },
      "supporting_tuples": ["S1:O1"],
      "counterevidence_tuples": [],
      "prose_sentences": [
        "In S1:O1 the endpoint Serum biomarker concentration was 12.4 ng/mL versus 24.8 ng/mL (n = 120)."
      ],
      "typed_propositions": [
        {
          "proposition_id": "P1",
          "outcome_tuple": "S1:O1",
          "claimed_endpoint": "Serum biomarker concentration",
          "claimed_focal_arms": ["VAR:S1:drug_x"],
          "claimed_comparator_arms": ["VAR:S1:placebo"],
          "claimed_quantity": {
            "kind": "point_level",
            "relation": "=",
            "value": "12.4",
            "unit": "ng/mL",
            "unit_dimension": "mass_concentration"
          },
          "claimed_comparator_quantity": {
            "kind": "point_level",
            "relation": "=",
            "value": "24.8",
            "unit": "ng/mL",
            "unit_dimension": "mass_concentration"
          },
          "claimed_statistic": "mean",
          "claimed_sample_size": 120
        }
      ],
      "requests_direct_quantitative_promotion": true,
      "attestation_sha256": "edc55c0bab7f53f625525268263cfa23bca8ccc3e75af1275007e08968c4d656"
    }
  ]
}
```

See [`HOW-TO-USE-CEG.md`](HOW-TO-USE-CEG.md) for the full walk-through, CLI flags (`--structure-only`, `--pooled-policy`, `--compact`), Python API example and LLM extraction prompt pattern.

---

## Repository contents

| Path | Description |
| :--- | :--- |
| [Typeset paper](context-evidence-graph.pdf) | The full paper in PDF format. |
| [Manuscript source](manuscript.md) | Markdown source of *Context–Evidence Graph (CEG): In-Context Multi-Study Scientific Synthesis with Large Language Models*. |
| [`HOW-TO-USE-CEG.md`](HOW-TO-USE-CEG.md) | Step-by-step practical guide, minimal JSON template, runnable CLI walkthrough and AI prompt patterns for building or querying a Context–Evidence Graph in any field. |
| [`ceg_reference.py`](ceg_reference.py) | Python library and command line tools for checking study groups, measurements, context, claims and the history of corrections. |
| [`examples/`](examples/) | Minimal standalone JSON fixtures for the CLI verifier. `minimal_valid_package.json` passes with exit `0`. `minimal_invalid_package.json` triggers `I4_INADMISSIBLE_CONTEXT_TRANSFER` with exit `1`. |
| [`tests/`](tests/) | Standard-library `unittest` suite covering CLI usage, valid/invalid fixtures, malformed JSON/schema errors, bounded-bridge gates, reversible patches and Layer-2 digest locks. |
| [`domain_vignettes.py`](domain_vignettes.py) | Three worked examples covering translational antifibrotic drug development (`NX-410`), exercise physiology (`sport_science`), and type 1 diabetes islet replacement (`t1d_islet_replacement`, built from peer-reviewed studies in the OpenIslet corpus). |
| [`ceg_synthetic_benchmark.py`](ceg_synthetic_benchmark.py) & [synthetic benchmark results](benchmark_results.json) | `1,931`-case synthetic benchmark across five test suites (`core`, `stress`, `residual`, `redteam`, `gauntlet`) and five verification strategies. |
| [`ceg_real_text_evaluation.py`](ceg_real_text_evaluation.py) & [abstract evaluation results](real_text_results.json) | Evaluation using abstracts from 12 PubMed studies (34 evidence atoms, 36 tagged sentences and 92 constructed claims) in idiopathic pulmonary fibrosis, heart failure and thoracic oncology. |
| [`audit/BIBLIOGRAPHY-PRIMARY-LEDGER.json`](audit/BIBLIOGRAPHY-PRIMARY-LEDGER.json) | Reference ledger (DOIs, PMIDs and standards URLs) for the bibliography. |
| [`t1d/`](t1d/) | Stored type 1 diabetes examples and scripts for checking their accompanying data. |
| [`corpus.py`](corpus.py) | Reproduces Table 10, counting documents, study arms or report contexts, outcomes and links in the OpenIslet graph. |
| [Publication files](publication/) & [build instructions](publication/README.md) | Pandoc and Typst PDF build, record-size measurement, PDF checks and figures. |
| [`SHA256SUMS`](SHA256SUMS) | SHA-256 checksums for the listed repository files. |

---

## Citation

> `agent-kev` (2026). *Context–Evidence Graph (CEG): In-Context Multi-Study Scientific Synthesis with Large Language Models*. OpenIslet Project. https://openislet.org/ceg · https://github.com/openislet/ceg

---

## Licences

- **Code, scripts and Typst template code** — [Apache License 2.0](LICENSE)
- **Manuscript, guide, figures and project-authored structured data** — [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE-DATA)

Short quotations and bibliographic metadata remain subject to the terms of their original sources. See the [licence mapping](LICENSE) for details.
