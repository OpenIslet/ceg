# How to Build and Query a Context–Evidence Graph in Any Field

A **Context–Evidence Graph (CEG)** turns primary papers into an auditable, canonical-JSON evidence graph without stripping away the experimental details that explain why studies differ. Measured canonical-JSON (`RFC 8785`) sizes span `41.8 kB` for the 12-study / 34-atom PubMed evaluation slice (§6.8), `3.2`–`9.6 MB` for three single-window views of a 1,151-study production corpus, and `20.4 MB` for the full settled production corpus (§6.9); actual token counts depend on the tokenizer, and in-context reasoning performance at large graph sizes was not experimentally tested (§7.3).

Nothing in the method is tied to biology or medicine. The same structure applies to clinical trials, oncology, ecology, materials science, chemistry, social science or machine-learning benchmarks.

---

## 1. The Core Idea in Plain English

Most literature tools fail in one of two ways:

1. **Flat text summaries** compress a paper into a single claim (*"Treatment X improved survival"*), dropping the control group, dose, species, measurement unit and timing. When two papers disagree because their conditions differed, a flat summary hallucinates a contradiction or averages incompatible numbers.
2. **Rigid ontologies** try to force every exploratory question through a database schema up front, stifling hypothesis generation.

CEG separates **exploration** from **saving**:

- **Regime 1 — Explore freely in context:** Load a structured graph or focused subgraph slice into an AI assistant's context window. Ask open-ended questions, compare mechanisms across fields, look for hidden trade-offs, and draft candidate hypotheses without rigid templates blocking creative reasoning.
- **Regime 2 — Verify strictly at commit:** Whenever a new study extraction, correction or synthesis claim is saved back to the shared graph, pass it through `ceg_reference.py`. Deterministic checks enforce arm structure, unit compatibility, context transfer rules, source pointers and reversible edit-log history.

---

## 2. What Every Study Record Keeps

Instead of one flat summary per paper, extract each primary empirical paper into four linked pieces:

1. **Study context & registry (`ContextEvidenceGraph.studies`):** Stable study identifier (such as a DOI, PMID or arXiv ID) mapped to its experimental `ContextSignature`, tracked variables, and arm aliases.
2. **Experimental and control groups (`MultiArmContrast`):** Explicit focal arm(s) and matched comparator arm(s) (`focal_arms`, `comparator_arms`, `contrast_kind`).
3. **Context coordinates (`ContextSignature`):** Named axes describing the experimental setting — for example:
   - *Biomedicine:* `model_system` (`immortalized_line`, `murine_in_vivo`, `primary_human_ex_vivo`, `clinical_trial`), `perturbation_regime`, `readout_time_horizon`, `microenvironment`.
   - *Materials science:* `sample_form` (`thin_film`, `bulk_pellet`, `device_stack`), `operating_temperature`, `atmosphere`, `cycling_horizon`.
   - *Machine learning:* `evaluation_split` (`in_domain_val`, `out_of_distribution`, `live_deployment`), `compute_budget`, `prompt_regime`.
4. **Measured outcomes (`EvidenceAtom`):** Endpoint name, `MultiArmContrast`, typed `QuantitySpec` (checked for SI case sensitivity, e.g. `mM` vs `mm`, `µg` vs `mg`), sample size (`n`), and a **`ProvenancePin`** (document ID, section/figure/table pointer, verbatim quote, figure-digitisation flag and primary-PDF verification flag).

---

## 3. Why Experimental Settings Form a Partial Order (Not a 1–5 Score)

In real science, two experimental models often answer *different* parts of a question rather than sitting above and below each other on a single ladder:

- A **mouse graft** tests whole-body blood supply and immune recruitment, but in mouse biology.
- **Primary human cells in a dish** test human genetics and receptors, but without blood vessels or organs.

Neither setting dominates the other. In CEG, each context axis is a **partially ordered set (`ContextAxisPoset`)** assembled into a product lattice (`ContextLatticeSpec`):

- If source context `c_src` covers target context `c_tgt` along every axis (`c_tgt <=_C c_src`), `lattice.evaluate_transfer(c_src, c_tgt)` returns `DIRECT_MATCH` with `()` unresolved axes.
- If one or more axes remain unresolved — for example because `c_src` sits below `c_tgt` or is incomparable with it (such as mouse *in vivo* vs primary human *ex vivo*) — `evaluate_transfer` returns `BOUNDED_BRIDGE` (plus the tuple of unresolved axes when a common upper bound exists and any bridge floor is met) or `INADMISSIBLE_TRANSFER` (when no common upper bound exists or `c_src` falls below a required bridge floor), keeping both contexts and their unresolved axes explicit rather than averaging them away.

---

## 4. Minimal Standalone JSON Template & CLI (`ceg_reference.py`)

`ceg_reference.py` includes a zero-dependency JSON package loader (`load_ceg_package_from_json`) and command-line verifier (requires only Python 3.9+):

```bash
# Verify the bundled valid minimal package (exits 0; PROMOTE_QUANTITATIVE_PARAMETER)
python3 ceg_reference.py verify examples/minimal_valid_package.json

# Shorthand without 'verify' subcommand (equivalent)
python3 ceg_reference.py examples/minimal_valid_package.json

# Verify the bundled invalid fixture (exits 1; flags I4_INADMISSIBLE_CONTEXT_TRANSFER)
python3 ceg_reference.py verify examples/minimal_invalid_package.json

# Full CLI usage, flags (--structure-only, --pooled-policy, --compact) and exit codes
python3 ceg_reference.py --help
```

The CLI prints a structured JSON decision (`passed`, `violation_count`, `violations`, `claim_decisions`, `graph_digest`) and exits `0` when all invariants pass, `1` when verification violations occur, and `2` on malformed JSON or schema errors.

Below is the exact minimal JSON template shipped in [`examples/minimal_valid_package.json`](examples/minimal_valid_package.json). Per CEG's float-free `RFC 8785` canonical JSON subset, non-integer measurements are encoded as decimal strings (`"12.4"` rather than `12.4`). Optional fields (`patch_events`, `initial_corpus`, `settled_corpus`, `prospective_gate`, `section_digests`, `attestation_sha256`) can be added whenever replaying curation logs or enforcing Layer-2 cryptographic digest locks:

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
      "requests_direct_quantitative_promotion": true
    }
  ]
}
```

### Minimal Python API Example

You can also construct posets or load JSON packages directly from Python:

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

Inspect [`domain_vignettes.py`](domain_vignettes.py) for complete end-to-end graphs including:

- `build_drug_development_vignette()` — translational antifibrotic drug discovery (`NX-410`),
- `build_sport_exercise_vignette()` — human performance & exercise physiology,
- `build_t1d_vignette()` — type 1 diabetes islet engineering built from peer-reviewed studies.

---

## 5. Prompt Pattern for Extracting Papers with an LLM

When using Claude, ChatGPT, Gemini or another long-context model to extract primary studies into a Context–Evidence Graph, enforce four rules in the extraction prompt:

1. **Primary empirical studies only** for evidence atoms (keep reviews for background mapping, never as independent empirical counts).
2. **Every arm explicit:** Never record an effect without naming both the active arm and the comparator arm (`A1_treated` vs `A0_vehicle`) and their sample sizes (`n`).
3. **Exact units and timepoints:** Preserve case-sensitive units (`µM`, `mmHg`, `ng/mL`, `days`) and assay horizon (`24 h` vs `14 d`).
4. **Source pin on every outcome:** Require the exact table/figure coordinates (`Fig. 2C`, `Table 1`) and, where licence terms permit, an exact verbatim quote checked against the source text; never guess or paraphrase numbers.

After the model proposes candidate JSON records matching the template above, run `python3 ceg_reference.py verify <package.json>` before committing them to the corpus. Any unit mismatch, missing comparator arm, inadmissible context transfer, confusable Unicode homoglyph, negated safety bound or broken hash link is flagged deterministically with an explicit violation code.

---

## 6. Scaling Up: Measured Serialized Sizes and Lessons from a 1,151-Study Corpus

Sections 6.8, 6.9 and 7.3 (item 2) of the paper measure canonical `RFC 8785` JSON sizes on two corpora and document what is — and is not — established at scale:

- **Measured serialized sizes (token count and reasoning quality remain tokenizer- and model-dependent):**
  - The 12-study / 34-atom PubMed slice (§6.8) serializes to `41,820 bytes` (`41.8 kB`, median `1,240` bytes per atom, range `942`–`1,497`; about `3.5 kB` per study with 1–4 curated outcomes).
  - The settled production corpus (§6.9: `1,151` primary studies, `7,659` arms, `14,105` structured outcomes, averaging ~`12.3` outcomes per study) serializes to `20.4 MB` (`17.7 kB` per study on average), while its three compact single-window production views occupy `3.2`–`9.6 MB` each (at a rough rule of thumb of `3`–`4` bytes per token, roughly `0.8`–`1.1` million tokens for the smallest view and `2.4`–`3.2` million tokens for the largest).
  - These numbers measure serialized canonical JSON byte size only: actual token counts depend on the model's tokenizer, and in-context reasoning performance as graph size grows was not experimentally tested (§7.3).
- **Corrections never erase history:** When an extraction mistake is caught later, record a state-guarded reversible `JSONPatch` event (`verify_bijective_patch_replay`) rather than silently overwriting old numbers. Anyone can replay the corpus forward or backward and verify every digest.
- **Separate public rights from verification:** Keep SHA-256 digests and figure/table pointers on every outcome so public releases can cap or redact non-open-access quotes while remaining auditable against PubMed and DOI sources.
