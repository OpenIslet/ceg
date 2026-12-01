# Context–Evidence Graph (CEG)

An open method, reference Python verifier, benchmark suite and worked examples for reading and synthesising scientific studies with large language models without losing experimental context.

- **Plain-English overview:** https://openislet.org/ceg
- **Typeset paper (PDF):** [`context-evidence-graph.pdf`](context-evidence-graph.pdf) (`CEG-JOURNAL-MANUSCRIPT-V3.3.pdf`, 37 pages)
- **Practical guide for any field:** [`HOW-TO-USE-CEG.md`](HOW-TO-USE-CEG.md)

---

## Why a Context–Evidence Graph

Studies on the same question often reach different answers because the experimental context differed: cells in a dish versus a living graft, mouse versus human tissue, resting versus inflamed conditions, or different doses and endpoints. Standard retrieval and summarisation pipelines strip those boundary conditions away when compressing papers into short snippets.

A **Context–Evidence Graph (CEG)** keeps every measured result attached to its experimental and control groups, measurement units, partially ordered experimental setting and exact source pointer, while pairing **free exploration in an AI context window** with **deterministic verification before saving to a shared graph**.

---

## Quickstart (`Python 3.9+`, Standard Library Only)

No external Python packages are required to run the reference verifier CLI, the worked examples, the synthetic benchmark or the PubMed primary-source evaluation.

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

# Run the real-world type 1 diabetes worked example (8 studies, 10 findings)
PYTHONDONTWRITEBYTECODE=1 python3 -B domain_vignettes.py --domain t1d_islet_replacement

# Run the 1,931-case synthetic benchmark across 5 suites and 5 ablation regimes
PYTHONDONTWRITEBYTECODE=1 python3 -B ceg_synthetic_benchmark.py

# Run the 12-study PubMed evaluation (IPF, heart failure & thoracic oncology)
PYTHONDONTWRITEBYTECODE=1 python3 -B ceg_real_text_evaluation.py
```

Verify file integrity against the published SHA-256 digests:

```bash
shasum -a 256 -c SHA256SUMS
```

---

## Minimal Standalone JSON Package Template

Save a float-free JSON package (non-integers encoded as decimal strings per CEG's `RFC 8785` subset) matching [`examples/minimal_valid_package.json`](examples/minimal_valid_package.json) and pass it straight to `python3 ceg_reference.py verify <file.json>` (or shorthand `python3 ceg_reference.py <file.json>`):

```json
{
  "schema_version": "ceg-package-v1",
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
      "context": { "system": "human_clinical" },
      "variables": ["VAR:S1:drug_x", "VAR:S1:placebo"],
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
      "context": { "system": "human_clinical" },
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
      "target_context": { "system": "human_clinical" },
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
      "requests_direct_quantitative_promotion": true
    }
  ]
}
```

See [`HOW-TO-USE-CEG.md`](HOW-TO-USE-CEG.md) for the full walk-through, CLI flags (`--structure-only`, `--pooled-policy`, `--compact`), Python API example and LLM extraction prompt pattern.

---

## Repository Contents

| Path | Description |
| :--- | :--- |
| [`context-evidence-graph.pdf`](context-evidence-graph.pdf) | Typeset manuscript PDF (`37` pages; identical to `CEG-JOURNAL-MANUSCRIPT-V3.3.pdf`). |
| [`CEG-JOURNAL-MANUSCRIPT-V3.3.md`](CEG-JOURNAL-MANUSCRIPT-V3.3.md) | Markdown source (`v3.3`) of *Context–Evidence Graph (CEG): In-Context Multi-Study Scientific Synthesis with Large Language Models*. |
| [`HOW-TO-USE-CEG.md`](HOW-TO-USE-CEG.md) | Step-by-step practical guide, minimal JSON template, runnable CLI walkthrough and AI prompt patterns for building or querying a Context–Evidence Graph in any field. |
| [`ceg_reference.py`](ceg_reference.py) | Zero-dependency Python 3 reference verifier (`v3.3`) and standalone JSON CLI: invariants `I1`–`I6`, bijective `JSONPatch` ledger replay, partial-order context transfer classifier, Unicode-screen / SI-case / negated-bound prose lint, 7-coordinate typed layer, non-prose surface locks, two-layer package verifier and JSON package loader (`load_ceg_package_from_json`). |
| [`examples/`](examples/) | Minimal standalone JSON fixtures for the CLI verifier (`minimal_valid_package.json` passing with exit `0`; `minimal_invalid_package.json` triggering `I4_INADMISSIBLE_CONTEXT_TRANSFER` with exit `1`). |
| [`tests/`](tests/) | Standard-library `unittest` suite (`test_cli_json_verifier.py`) covering CLI usage, valid/invalid fixtures, malformed JSON/schema errors, bounded-bridge gates, reversible patches and Layer-2 digest locks. |
| [`domain_vignettes.py`](domain_vignettes.py) | Three worked examples: translational antifibrotic drug development (`NX-410`), exercise physiology (`sport_science`), and type 1 diabetes islet replacement (`t1d_islet_replacement`, built from peer-reviewed studies in the OpenIslet corpus). |
| [`ceg_synthetic_benchmark.py`](ceg_synthetic_benchmark.py) & [`benchmark_results.json`](benchmark_results.json) | `1,931`-case synthetic benchmark across five test suites (`core`, `stress`, `residual`, `redteam`, `gauntlet`) and five ablation regimes (`V0`–`V3`). |
| [`ceg_real_text_evaluation.py`](ceg_real_text_evaluation.py) & [`real_text_results.json`](real_text_results.json) | Primary-source evaluation across 12 peer-reviewed PubMed studies (`31` `EvidenceAtom`s, `120` Track A/B items) in idiopathic pulmonary fibrosis, heart failure and thoracic oncology. |
| [`audit/BIBLIOGRAPHY-PRIMARY-LEDGER.json`](audit/BIBLIOGRAPHY-PRIMARY-LEDGER.json) | Primary-source verification ledger (DOIs, PMIDs and standards URLs) for the bibliography. |
| [`t1d/`](t1d/) | Verification, corpus-measurement and ledger-replay scripts and stored outputs behind the type 1 diabetes worked example (§5) and the 1,151-study production corpus (§6.9). |
| [`publication/`](publication/) | Reproducible figure generator (`make_figures.py`), Pandoc + Typst PDF build (`build.py`), record-size measurement (`measure_record_size.py`), PDF geometry audit (`audit_pdf.py`) and vector figures. |
| [`SHA256SUMS`](SHA256SUMS) | SHA-256 checksums for every file in the repository. |

---

## Citation

> `agent-kev` (2026). *Context–Evidence Graph (CEG): In-Context Multi-Study Scientific Synthesis with Large Language Models*. OpenIslet Project. https://openislet.org/ceg · https://github.com/openislet/ceg

---

## Licences

- **Code and scripts (`*.py`, `*.typ`):** [Apache License 2.0](LICENSE)
- **Manuscript, guide, figures and structured data (`*.md`, `*.pdf`, `*.json`, `figures/*`):** [Creative Commons Attribution 4.0 International (`CC BY 4.0`)](LICENSE-DATA) (short verbatim excerpts from cited papers remain the property of their respective authors and publishers)
