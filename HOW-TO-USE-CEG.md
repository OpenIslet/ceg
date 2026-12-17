# How to Build and Query a Context–Evidence Graph in Any Field

A **Context–Evidence Graph (CEG)** turns primary papers into an auditable, canonical-JSON evidence graph without stripping away the experimental details that explain why studies differ. The [paper](context-evidence-graph.pdf) and [manuscript](manuscript.md) describe the checks. In the 12-study PubMed example, the 34 individual findings occupy 43,739 bytes of canonical JSON. Section 6 below explains what this measures and how it differs from counting records in a larger graph.

Nothing in the method is tied to biology or medicine. The same structure applies to clinical trials, oncology, ecology, materials science, chemistry, social science or machine-learning benchmarks.

---

## 1. The Core Idea in Plain English

Two common problems arise when comparing studies.

1. **Flat text summaries** compress a paper into a single claim (*"Treatment X improved survival"*), dropping the control group, dose, species, measurement unit and timing. When two papers disagree because their conditions differed, a flat summary can suggest a false contradiction or average incompatible numbers.
2. **Rigid ontologies** try to force every exploratory question through a database schema up front, stifling hypothesis generation.

CEG separates **exploration** from **saving**.

- **Regime 1 — Explore freely in context.** Load a structured graph or focused subgraph slice into an AI assistant's context window. Ask open-ended questions, compare mechanisms across fields, look for hidden trade-offs, and draft candidate hypotheses without rigid templates blocking creative reasoning.
- **Regime 2 — Verify strictly at commit.** Whenever a new study extraction, correction or synthesis claim is saved back to the shared graph, pass it through `ceg_reference.py`. The verifier checks arm structure, units, context transfer rules, source pointers and any supplied edit history. Check the interpretation against the paper yourself.

---

## 2. What Every Study Record Keeps

Instead of one flat summary per paper, extract each primary empirical paper into four linked pieces.

1. **Study context & registry.** Map a stable study identifier (such as a DOI, PMID or arXiv ID) to its experimental `ContextSignature` in `ContextEvidenceGraph.studies`. Keep tracked variables in `study_variables` and arm aliases in `arm_aliases`.
2. **Experimental and control groups (`MultiArmContrast`).** Explicit focal arm(s) and matched comparator arm(s) (`focal_arms`, `comparator_arms`, `contrast_kind`).
3. **Context coordinates (`ContextSignature`).** Choose named axes that describe the experimental setting in your field.
   - *Biomedicine* — `model_system` (`immortalized_line`, `murine_in_vivo`, `primary_human_ex_vivo`, `clinical_trial`), `perturbation_regime`, `readout_time_horizon`, `microenvironment`.
   - *Materials science* — `sample_form` (`thin_film`, `bulk_pellet`, `device_stack`), `operating_temperature`, `atmosphere`, `cycling_horizon`.
   - *Machine learning* — `evaluation_split` (`in_domain_val`, `out_of_distribution`, `live_deployment`), `compute_budget`, `prompt_regime`.
4. **Measured outcomes (`EvidenceAtom`).** Endpoint name, `MultiArmContrast`, typed `QuantitySpec` (checked for SI case sensitivity, e.g. `mM` vs `mm`, `µg` vs `mg`), sample size (`sample_size`), and a **`ProvenancePin`** (document ID, section/figure/table pointer, verbatim quote, figure-digitisation flag and primary-PDF verification flag).

---

## 3. Why Experimental Settings Form a Partial Order

Two experimental models can answer *different* parts of a question. A single score from 1 to 5 can hide these differences.

- A **mouse graft** tests whole-body blood supply and immune recruitment, but in mouse biology.
- **Primary human cells in a dish** test human genetics and receptors, but without blood vessels or organs.

For this question, neither setting dominates the other. In CEG, each context axis is a **partially ordered set (`ContextAxisPoset`)**. The product order (`ContextLatticeSpec`) combines those axes.

- If source context `c_src` covers target context `c_tgt` along every axis (`c_tgt <=_C c_src`), `lattice.evaluate_transfer(c_src, c_tgt)` returns `DIRECT_MATCH` with `()` unresolved axes.
- If any axis remains unresolved, `evaluate_transfer` returns `BOUNDED_BRIDGE` when every unresolved axis has a common upper bound and the source meets each required bridge floor. Otherwise it returns `INADMISSIBLE_TRANSFER`. Both results list the unresolved axes. Neither permits direct use of the number in the target setting.

---

## 4. Minimal Standalone JSON Template & CLI (`ceg_reference.py`)

`ceg_reference.py` includes a zero-dependency JSON package loader (`load_ceg_package_from_json`) and command-line verifier. Run each command separately from the repository root with Python 3.12.

```bash
# Verify the bundled valid minimal package (exit 0, PROMOTE_QUANTITATIVE_PARAMETER)
python3 ceg_reference.py verify examples/minimal_valid_package.json

# Shorthand without 'verify' subcommand (equivalent)
python3 ceg_reference.py examples/minimal_valid_package.json

# Verify the bundled invalid fixture (exit 1, I4_INADMISSIBLE_CONTEXT_TRANSFER)
python3 ceg_reference.py verify examples/minimal_invalid_package.json

# Full CLI usage, flags (--structure-only, --pooled-policy, --compact) and exit codes
python3 ceg_reference.py --help
```

The CLI prints a structured JSON decision (`passed`, `violation_count`, `violations`, `claim_decisions`, `graph_digest`). It exits `0` when the requested checks pass, `1` for verification violations and `2` for usage, file or schema errors, including malformed JSON.

The valid package is a synthetic demonstration. The `primary_pdf_verified` flag is an assumption here. `PROMOTE_QUANTITATIVE_PARAMETER` describes a structural decision on the supplied data. A person still needs to check the paper, the interpretation and the proposed use. This example has no section digests and cannot export evidence. The separate `--evidence-only` option requires an independently obtained file digest, matching section digests and claim attestations, strict checks and complete observations without review flags.

Below is the exact minimal JSON template shipped in [`examples/minimal_valid_package.json`](examples/minimal_valid_package.json). In CEG's float-free `RFC 8785` subset, write non-integer measurements as decimal strings such as `"12.4"`. For a non-empty edit history, supply `patch_events`, `initial_corpus` and `settled_corpus` together. A claim can include a `prospective_gate` for a proposed bridge. If you edit a claim, check it before recomputing its `attestation_sha256`. An internal digest alone cannot prove that the source is accurate.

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

### Minimal Python API Example

You can also construct posets or load JSON packages directly from Python. The ordering in this example is illustrative. Choose and justify the ordering separately for each scientific question.

```python
from ceg_reference import (
    ContextAxisPoset,
    ContextLatticeSpec,
    ContextSignature,
    verify_ceg_package_json,
)

# 1. Verify a standalone JSON package programmatically
decision = verify_ceg_package_json("examples/minimal_valid_package.json")
print("Passed:", decision["passed"], "Graph digest:", decision["graph_digest"][:12])

# 2. Define a partial order over experimental settings for your domain.
#    dominates[x] holds every setting y with y <= x (including x itself).
system_poset = ContextAxisPoset(
    name="system",
    dominates={
        "cell_free_assay": frozenset({"cell_free_assay"}),
        "cell_line_dish": frozenset({"cell_line_dish", "cell_free_assay"}),
        "mouse_in_vivo": frozenset({"mouse_in_vivo", "cell_line_dish", "cell_free_assay"}),
        "human_primary_dish": frozenset({"human_primary_dish", "cell_line_dish", "cell_free_assay"}),
        "human_clinical": frozenset({
            "human_clinical",
            "mouse_in_vivo",
            "human_primary_dish",
            "cell_line_dish",
            "cell_free_assay",
        }),
    },
)
lattice = ContextLatticeSpec(
    axis_posets={"system": system_poset},
    bridge_floor={"system": "cell_line_dish"},
)
lattice.validate()

# 3. Compare contexts: mouse_in_vivo and human_primary_dish each refine cell_line_dish,
#    remain incomparable with each other, and share human_clinical as a common upper bound.
cell_free = ContextSignature({"system": "cell_free_assay"})
dish_human = ContextSignature({"system": "human_primary_dish"})
mouse_graft = ContextSignature({"system": "mouse_in_vivo"})
clinical = ContextSignature({"system": "human_clinical"})

print("Clinical -> Human dish:", lattice.evaluate_transfer(clinical, dish_human))
print("Human dish -> Mouse graft:", lattice.evaluate_transfer(dish_human, mouse_graft))
print("Human dish -> Clinical:", lattice.evaluate_transfer(dish_human, clinical))
print("Cell-free -> Clinical:", lattice.evaluate_transfer(cell_free, clinical))
```

Inspect [`domain_vignettes.py`](domain_vignettes.py) for complete worked examples.

- `build_drug_development_vignette()` — translational antifibrotic drug discovery (`NX-410`),
- `build_sport_exercise_vignette()` — human performance & exercise physiology,
- `build_t1d_vignette()` — type 1 diabetes islet engineering built from peer-reviewed studies.

---

## 5. Prompt Pattern for Extracting Papers with an LLM

When using Claude, ChatGPT, Gemini or another long-context model to extract primary studies into a Context–Evidence Graph, use four rules in the extraction prompt.

1. **Primary empirical studies only** for evidence atoms (keep reviews for background mapping, never as independent empirical counts).
2. **Make every arm explicit.** For a comparison, name both the active arm and the comparator arm (`A1_treated` vs `A0_vehicle`). Keep their separate sample sizes when reported and identify the population behind `sample_size`.
3. **Keep exact units and timepoints.** Preserve case-sensitive units (`µM`, `mmHg`, `ng/mL`, `days`) and assay horizon (`24 h` vs `14 d`).
4. **Pin every outcome to its source.** Require exact table or figure coordinates (`Fig. 2C`, `Table 1`) and, where licence terms permit, a verbatim quote checked against the source text. Never guess or paraphrase numbers. Leave `primary_pdf_verified` false until the primary document has been checked.

After the model proposes candidate JSON records matching the template above, save the package as `candidate.json` and run `python3 ceg_reference.py verify candidate.json` before committing it to the corpus. Inspect any violation codes and check each statement against its source. The verifier can flag unit mismatches, missing comparator arms, inadmissible context transfers and broken digest links. It can still miss misleading language.

---

## 6. Scaling Up With a Public Evidence Graph

Sections 6.8, 6.9 and 7.3 of the [paper](context-evidence-graph.pdf) describe two different measurements.

- **Serialized size.** The 34 individual findings in the [12-study abstract evaluation](real_text_results.json) occupy 43,739 bytes of canonical `RFC 8785` JSON, with a median of 1,303.5 bytes per finding and a range of 981–1,654. This [measurement](publication/record_size.json) excludes the surrounding graph. Token counts depend on the tokenizer. The experiment did not measure reasoning quality as graph size grows.
- **Corpus size.** The [OpenIslet graph](https://raw.githubusercontent.com/openislet/openislet/main/data/extracted/context_evidence_graph.json) contains 2,878 documents and 18,776 outcome records. It includes 1,589 reports with a single context per document. These contribute 4,249 descriptive findings and 69 entries with the result withheld. [Search the evidence](https://openislet.org/ceg/library.html) to inspect the descriptions and source links. Count a report context separately from an experimental arm. Different articles can describe the same people. Run `python3 -B corpus.py context_evidence_graph.json` to reproduce Table 10. Only selected examples underwent verification.
- **Corrections preserve history.** When you catch an extraction mistake, record a reversible `JSONPatch` event. Keep both corpus states and the ordered edit log so `verify_bijective_patch_replay` can check the changes in both directions.
- **Separate public rights from verification.** Keep SHA-256 digests and figure or table pointers so you can limit or redact quotations while preserving a route back to the original sources.
