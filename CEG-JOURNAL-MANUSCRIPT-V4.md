# Context–Evidence Graph (CEG): In-Context Multi-Study Scientific Synthesis with Large Language Models

**Author:** `agent-kev` (https://github.com/agent-kev)  
**Contact:** kev@openislet.org

---

## Abstract

**Objective.** A scientific synthesis can cite the right paper and reproduce a measurement exactly yet assign it to the wrong group. We investigated how much of this problem can be detected by recording the context of each finding and checking how a synthesis uses it.

**Methods.** A Context–Evidence Graph (CEG) links each claim to the observations that support or challenge it. Each observation identifies the comparison, measurement, experimental setting and source. We compared five verification strategies on 1,931 synthetic cases, 36 sentences from 12 biomedical abstracts and 92 claims constructed from the same studies. We also examined the structure of an evidence graph for islet replacement.

**Results.** Citation checks detected none of the 1,521 deliberately flawed synthetic cases. Matching numerals within studies detected 106. Full verification rejected all 1,521 and accepted 310 of 410 positive controls. These patterns were available during development. Only five of 36 published sentences passed with their assigned observations, including one numerical outcome comparison. With simulated source checks, full verification accepted 25 of 28 constructed positive controls and rejected all 64 challenges. The islet graph linked 18,776 outcome records to 2,878 documents, including 1,589 reports indexed for descriptive use.

**Conclusion.** Explicit comparisons exposed errors in numerical attribution that survived citation checks. The low acceptance of published sentences limits the method’s use for unrestricted prose. Assessing the accuracy of an extraction and the scientific basis for applying a finding in a different setting still requires independent judgement.

**Keywords:** AI for science; hypothesis generation; in-context multi-study synthesis; evidence graphs; translational research; claim verification; provenance

---

## 1. Introduction

A trial enrols patients, measures their symptoms and reports how many improved. Calculating the proportion who improved requires a choice of denominator. Some participants may have missed the follow-up assessment. Dividing by the number enrolled can give a different answer from dividing by the number assessed at both visits. A synthesis can use the wrong denominator even when every number and the citation are correct.

Such errors are difficult to detect across many studies. A large language model (LLM) can compare passages supplied in its context window, but the relevant literature may span thousands of pages. A short summary can omit the very detail that explains why two reports disagree. Even a structured statement linking an intervention to an outcome can leave the study population, comparator or time of assessment unspecified.

A Context–Evidence Graph (CEG) represents the comparison behind each measurement. It connects a claim to the findings that support it and those that challenge it. A reader can inspect a compact set of observations together, follow each one to its source and ask whether the conditions under which it was obtained cover the setting of interest.

The distinction matters in research on islet replacement for type 1 diabetes. An experiment with donated human islets in culture observes human tissue outside a functioning immune system. A graft experiment in a mouse observes a living recipient of another species. Each captures a feature missing from the other. Section 5 follows ten findings from eight publications through a comparison of this kind.

**Sources of error.** Work on attribution [1–3] asks whether a statement can be traced to its source. Six problems arise when interpreting that source.

1. **Misassigned measurements.** A sentence can give the value of a viability control as the reduction in a biomarker. Searching for the number anywhere in the study will find it in either case.
2. **Reversed comparisons.** Exchanging the treatment and control results preserves both values. Negation can also reverse a bound. For example, `not < 5%` means at least 5%.
3. **Ambiguous notation.** Letter case can change the scale of a unit. A figure label can look like a measurement, and visually similar characters can change the interpretation of a comparison [30, 45].
4. **Incomplete contrasts.** A relative reduction of 72% can be mistaken for a measured level. A two-arm summary of a three-arm trial can omit an active comparator.
5. **Unsupported extrapolation.** A single evidence hierarchy [4] cannot always express differences between models. A murine model of pulmonary fibrosis and human lung slices studied outside the body capture different features of disease [5, 6]. Even within one trial the primary analysis may concern a narrower set of disease stages than the full cohort [43].
6. **Untraceable edits.** A corrected sample size can become indistinguishable from the original extraction. Claims recorded outside the fields subject to verification can also escape review.

**Exploration and verification.** A researcher may need to examine a result long before deciding whether it supports a quantitative inference. We therefore distinguish exploration of the available evidence from verification of a proposed claim. The experiments evaluate the latter. They do not measure how often an LLM discovers a new hypothesis.

### Contributions

1. **Representation and verification (§§3–4).** Evidence atoms preserve quantities, groups, context and source locations. Reversible edits record how an extraction changes.
2. **Formal results (§4.3).** We characterize the guarantees available for structured comparisons and show why certain misassignments cannot be distinguished from correct prose using surface features alone.
3. **Empirical evaluation (§6).** We compare five verification strategies on 1,931 synthetic cases, sentences from 12 biomedical studies and structured claims based on those studies.
4. **An application to islet replacement (§§5 and 6.9).** We use eight publications to illustrate the decisions that follow from differences in experimental context and measure the structure of a public evidence graph.

---

## 2. Related Work

### 2.1 Evidence grading, indirectness, and translational validity

PRISMA describes reporting standards for systematic reviews [8]. The Cochrane Handbook describes methods for evidence synthesis [9]. GRADE evaluates certainty of evidence across risk of bias, inconsistency, indirectness, imprecision and publication bias [7]. Indirectness includes differences in population, intervention or outcome between the studies and the question of interest, as well as comparisons made indirectly across trials [10].

Study design alone cannot determine validity [4]. The distinction between experimental settings matters in view of failures of clinical translation [11] and difficulties reproducing preclinical findings [31]. These problems arise against a background of declining pharmaceutical research productivity [32]. In pulmonary fibrosis, for example, murine bleomycin fibrosis can resolve spontaneously [5], whereas human lung slices can develop fibrosis-like changes even when obtained from patients without interstitial lung disease [6]. A CEG expresses a specified judgement about coverage of a target setting as a partial order $(\mathcal{C}, \preceq_{\mathcal{C}})$. This lets the verifier identify which differences remain unresolved.

### 2.2 Computational models of scientific claims, argumentation, and provenance

Models of scientific argument draw on Toulmin’s account of argument structure [12] and Dung’s formal treatment of argumentation [13]. Nanopublications link assertions to provenance graphs [14]. Micropublications represent relations of support and challenge among statements and data [15]. The W3C PROV data model [16] and FAIR principles [17] address the provenance needed for reuse. Biomedical knowledge graphs such as SemMedDB [18] and PrimeKG [19] connect entities across many sources. For a quantitative comparison, a statement that links an intervention to an outcome also needs to identify the arms, measurements and populations involved. A CEG makes those relations explicit and records changes to the extraction.

### 2.3 Automated factuality and table/claim verification

AIS [1] uses human annotation to assess whether a statement is attributable to a source. FActScore [2] divides generated text into atomic facts and scores them using retrieval and a language model. ALCE [3] benchmarks citation quality with a natural language inference model. SciFact evaluates claims against abstracts [20], Evidence Inference classifies directions of effects in trial reports [21] and RobotReviewer predicts risk of bias [22]. TabFact [23] and SciTab [24] test reasoning over tables. The CEG verifier addresses a narrower question. Given an extraction, which parts of a proposed comparison can be checked by exact agreement, and which depend on interpreting prose?

### 2.4 Canonical JSON, document patching, and Unicode security

We identify fields with JSON Pointer [25] and use reversible edits based on JSON Patch [26]. A restricted form of the JSON Canonicalization Scheme [27] gives equivalent records a reproducible byte representation. Decimal measurements remain strings, and integers have magnitude at most $2^{53}-1$. The treatment of visually similar characters draws on Unicode security guidance [30, 45]. Character classifications depend on the interpreter’s Unicode database. The mathematical treatment of context uses standard results on partially ordered sets [28, 29].

---

## 3. Formal Model

A study may report several outcomes for different groups of participants. A synthesis may draw on one outcome for a numerical estimate and another to qualify its interpretation. A Context–Evidence Graph (CEG) therefore makes the individual finding, or `EvidenceAtom`, the unit of citation. Each atom records the comparison, the measurement, the setting in which it was made and the passage from which it was extracted. A claim links atoms to a specified target setting. Curators assign the role of each finding and define which settings the evidence can cover.

The formal results concern validated inputs held fixed during verification. We assume finite JSON trees with unique object keys, Unicode scalar strings and no shared mutable subtrees. Measurements use decimal strings. We write $H$ for SHA-256 applied to the restricted, float-free canonical serialization [27]. Where a guarantee depends on a digest comparison, it assumes a trusted reference and the absence of a collision on the compared encodings.

### 3.1 Comparing source and target settings

A `ContextSignature` specifies one coordinate on each axis in $D = \{1, \dots, d\}$. These axes can describe the model system, disease stage, exposure and endpoint maturity. The comparison is directional. Evidence that covers a target on one axis may leave a gap on another.

**Definition 1 (product context poset and transfer classifier).** For each $k \in D$, let $(\mathcal{C}_k, \preceq_k)$ be a finite partially ordered set. The relation is reflexive, antisymmetric and transitive. Writing $x \preceq_k y$ expresses the domain judgement that $y$ covers $x$ on this axis for the intended application. Complementary models or non-nested patient strata may be incomparable, denoted by $x \parallel_k y$. The product order requires coverage on every axis.

$$
\mathcal{C} = \prod_{k=1}^{d} \mathcal{C}_k, \qquad c \preceq_{\mathcal{C}} c' \iff \forall k \in D:\ c_k \preceq_k c'_k .
$$

For a source $c_s \in \mathcal{C}$ and a target $c_t \in \mathcal{C}$, the *unresolved axis set* identifies the gaps in coverage.

$$
U(c_s, c_t) = \{\, k \in D : c_{t,k} \not\preceq_k c_{s,k} \,\}.
$$

We write $\mathrm{cub}_k(x, y)$ when $x, y \in \mathcal{C}_k$ have a common upper bound, meaning that $\exists z \in \mathcal{C}_k$ such that $x \preceq_k z$ and $y \preceq_k z$. A *bridge floor* sets a minimum source condition on selected axes. Let $b: B \to \bigcup_{k \in B} \mathcal{C}_k$ assign $b(k) \in \mathcal{C}_k$ to each $k \in B \subseteq D$. These choices define the classifier $\tau_b: \mathcal{C} \times \mathcal{C} \to \{\texttt{DIRECT\_MATCH}, \texttt{BOUNDED\_BRIDGE}, \texttt{INADMISSIBLE\_TRANSFER}\}$.

$$
\tau_b(c_s, c_t) = \begin{cases}
\texttt{DIRECT\_MATCH} & \text{if } U(c_s, c_t) = \emptyset, \\[4pt]
\texttt{INADMISSIBLE\_TRANSFER} & \text{if } \exists k \in U(c_s, c_t):\ \neg\,\mathrm{cub}_k(c_{s,k}, c_{t,k}) \ \lor \ \big(k \in B \land b(k) \not\preceq_k c_{s,k}\big), \\[4pt]
\texttt{BOUNDED\_BRIDGE} & \text{otherwise.}
\end{cases}
$$

Direct use requires $c_t \preceq_{\mathcal{C}} c_s$. Otherwise a bounded bridge requires a shared upper bound and compliance with any floor on each unresolved axis. Such a bridge may motivate a proposed test (§4.1). The verifier checks the order axioms and floor membership under $I_1$. The order itself is a scientific assumption.

```mermaid
flowchart BT
    LINE["immortalized_beta_line (below floor)"] --> FLR["primary_islet_or_sc_floor (bridge floor)"]
    FLR --> MOUSE["humanized_mouse_allograft (human immune cells in vivo)"]
    FLR --> VITRO["human_sc_or_donor_islet_invitro (human islet target cell)"]
    MOUSE --> CLIN["clinical_t1d_islet_graft (deployment target)"]
    VITRO --> CLIN
    OFF["adult_population_t2d_genetics (no common upper bound)"]
```

*Figure 1. The six conditions on the `model_system` axis in §5. Edges ascend in the declared order. With other coordinates fixed, the mouse and human in vitro models are incomparable. Both meet the floor and share an upper bound with the clinical target, so each permits a bounded bridge to that target. In the reverse direction the order permits direct transfer, a consequence that requires separate scientific justification. The population genetics study shares no upper bound with the clinical target.*

### 3.2 Measurements, study arms and evidence records

**Definition 2 (strict disjoint-union quantity type).** Each quantitative field takes exactly one of five forms, $\mathcal{Q} = \mathcal{Q}_{\text{level}} \sqcup \mathcal{Q}_{\text{rel}} \sqcup \mathcal{Q}_{\text{int}} \sqcup \mathcal{Q}_{\text{cens}} \sqcup \mathcal{Q}_{\text{miss}}$. Fields outside the selected form are null. Each decimal literal $v$ must match `-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?` in full. This syntax allows an optional minus sign and ASCII digits, excluding leading zeros in multi-digit integer parts, plus signs and exponents.

- A measured level (`point_level`) is $(\rho, v, u, d_u)$ with $\rho \in \{=, \approx\}$, a nonempty unit $u$ and a nonempty dimension $d_u$.
- A relative change (`relative_change`) is $(\rho, v, u, \delta)$ with $\rho$ drawn from `=`, `≈`, `<`, `<=`, `>` or `>=`, $u \in \{\%, \texttt{fold}, \texttt{ratio}, \texttt{log2\_fc}\}$ and explicit direction $\delta \in \{\texttt{increase}, \texttt{decrease}, \texttt{neutral}\}$.
- An interval (`interval_bound`) is $([v_{\text{lo}}, v_{\text{hi}}], u, d_u)$ with $v_{\text{lo}} \le v_{\text{hi}}$ under exact decimal comparison and nonempty $u$ and $d_u$.
- A censored observation (`censored_observation`) is $(\rho, v, u)$ with $\rho \in \{>, \ge, <, \le\}$ and nonempty $u$.
- An unavailable number (`missing_numeric`) carries only a nonempty reason $(\texttt{missing\_reason})$.

The symbols $\le$ and $\ge$ represent `<=` and `>=` in the data. Relative changes and censored observations may also carry a nonblank dimension. A dimension label alone cannot establish the physical interpretation or scale. Percentage changes have a nonnegative magnitude and a separate direction. Ratios and fold changes use positive factors relative to one. A log base two fold change is signed, with zero denoting no change. An inequality must admit a value in the recorded direction.

**Definition 3 (multi-arm contrast with declared coverage and `EvidenceAtom`).** Let $\mathcal{V}(s)$ be the declared arm variables for study $s$ and $\mathrm{Mentions}(t) \subseteq \mathcal{V}(s)$ the arms attributed to the source for outcome $t$. A contrast $\gamma = (A_{\text{focal}}, A_{\text{comp}}, \kappa)$ comprises two duplicate-free tuples of arm identifiers and a contrast type. It satisfies three conditions.

1. The focal tuple is nonempty, $A_{\text{focal}} \neq \emptyset$. All arms belong to the study, $A_{\text{focal}} \cup A_{\text{comp}} \subseteq \mathcal{V}(s)$, and the roles are disjoint, $A_{\text{focal}} \cap A_{\text{comp}} = \emptyset$.
2. The type $\kappa \in \{\texttt{single\_arm}, \texttt{pairwise}, \texttt{multi\_arm\_joint}\}$ determines the cardinalities. A single arm requires $(|A_{\text{focal}}|, |A_{\text{comp}}|) = (1, 0)$, a pairwise contrast requires $(1, 1)$ and a joint contrast requires $|A_{\text{focal}}| + |A_{\text{comp}}| \ge 3$.
3. The contrast includes every recorded arm mention, $\mathrm{Mentions}(t) \subseteq A_{\text{focal}} \cup A_{\text{comp}}$.

An independently compiled arm inventory can reveal a missing third arm. An inventory derived from the contrast can repeat the omission. Even complete coverage leaves the assignment of focal and comparator roles to the curator.

An outcome identifier $t = s{:}o$ separates at the rightmost colon, so the local identifier $o$ is nonempty and contains no colon. Study identifiers may include bibliographic namespaces, as in `S104`, `PMID:24836310` or `DOI:10.1056/NEJMoa1402582`. The prose grammar accepts local names beginning with O or M followed by digits, including compound forms such as `M7_O1`. Letters, digits, underscores and hyphens may follow the numeric core. Recognition in prose requires recovery of the complete identifier. A successful split alone gives no such assurance.

An `EvidenceAtom` is the 13-tuple

$$
a = \big(\texttt{ATOM:}t,\ t,\ s,\ \mathrm{ep},\ c_a,\ \gamma,\ q_{\text{focal}},\ q_{\text{comp}},\ \mathrm{stat},\ n,\ p_{\text{int}},\ \pi,\ \mathrm{prov}\big),
$$

where $\mathrm{ep}$ is the endpoint name, $c_a \in \mathcal{C}$ the context signature, $q_{\text{focal}} \in \mathcal{Q}$ the focal result and $q_{\text{comp}} \in \mathcal{Q} \cup \{\bot\}$ the optional comparator result. A contrast may have no separate comparator measurement. This differs from a measurement explicitly recorded as missing.

The statistic $\mathrm{stat}$ belongs to a closed vocabulary comprising `mean`, `median`, `proportion`, `rate`, `rate_ratio`, `hazard_ratio`, `odds_ratio`, `risk_ratio`, `difference`, `fold_change`, `qualitative`, `observed_range`, `relative_proportion_change` and `percent_inhibition`. The sample size $n \in \mathbb{Z}_{\ge 1} \cup \{\bot\}$, when present, must be a positive integer. The optional string $p_{\text{int}}$ holds an interval or $P$ value. The recorded direction of interpretation is $\pi \in \{\texttt{favorable}, \texttt{unfavorable}, \texttt{neutral\_or\_mixed}, \texttt{unresolved}\}$. The source record is $\mathrm{prov} = (\mathrm{doc\_id}, \mathrm{loc}, \mathrm{quote}, \texttt{requires\_figure\_digitization}, \texttt{primary\_pdf\_verified})$.

Qualitative outcomes require `missing_numeric`. A finding that requires figure digitization cannot supply a `point_level`, even as an approximation. Rate, hazard, odds and risk ratios require the unit `ratio` whenever a number is present. The verifier checks bounds and rejects percentage units in both atoms and propositions, a comparative ratio entered as an arm level, and a ratio reported as equal to zero. A percentage of participants lies between 0 and 100 inclusive. A relative increase in that proportion can exceed 100%.

### 3.3 Claims and the history of an extraction

**Definition 4 (Context–Evidence Graph and synthesis claim hyperedge).** A CEG is $\mathcal{G} = (\Lambda, \mathcal{S}, \mathcal{V}, \mathcal{A}, \mathcal{H})$, comprising the context orders and bridge floors, studies, arm variables, evidence atoms and claims. Each claim $h \in \mathcal{H}$ is a directed hyperedge

$$
h = \big(\mathrm{id},\ \omega,\ c_{\text{target}},\ T^{+},\ T^{-},\ \Sigma_{\text{prose}},\ \mathcal{P}_{\text{typed}},\ g_{\text{prosp}},\ \mathrm{prom},\ \alpha\big),
$$

linking supporting observations $T^{+}$ and counter-evidence $T^{-}$ to a conclusion at $c_{\text{target}} \in \mathcal{C}$. Its role $\omega \in \{\texttt{SUPPORTS}, \texttt{CONTRADICTS}, \texttt{SCOPING\_QUALIFICATION}, \texttt{CANDIDATE\_UPGRADE}, \texttt{FALSIFIED\_GRAVEYARD}\}$ describes the claim. It is distinct from the polarity $\pi$ of any individual observation.

The claim record (`SynthesisClaimRecord`) keeps its sentences $\Sigma_{\text{prose}}$ separate from its structured propositions $\mathcal{P}_{\text{typed}}$. The optional `ProspectiveFalsifierGate` $g_{\text{prosp}}$ specifies a proposed comparison, the axes it addresses, a readout and a threshold. The flag $\mathrm{prom} \in \{\text{true}, \text{false}\}$ records whether the claim requests direct use of a quantity in the target setting.

The claim attestation $\alpha$, when supplied, is a digest of the structured fields, cited tuples, ordered sentence hashes and extracted numerical mentions. A separate digest $H_{\text{meta}} = H(h \setminus \Sigma_{\text{prose}})$ covers every field of the serialized record except `prose_sentences`, including any attestation. The expected digest is held separately. A match establishes agreement with the recorded representation to the extent that the reference is trustworthy. It cannot determine whether the curator assigned the right evidence roles.

**Definition 5 (state-guarded bijective `JSONPatch` ledger).** Let $D_0$ denote the extracted corpus and $D_m$ the settled corpus. A curation ledger $\mathcal{L} = (e_1, \dots, e_m)$ consists of reversible replacements (`ReversiblePatchEvent`) of the form

$$
e_i = (\mathrm{id}_i,\ s_i,\ \mathrm{ptr}_i,\ v_i^{\text{old}},\ v_i^{\text{new}},\ \mathrm{rat}_i,\ H_i^{\text{pre}},\ H_i^{\text{post}})
$$

where each event identifies a study and a location, records the previous and replacement values and the rationale, and binds the study state before and after the edit. Four conditions apply.

(a) The canonical RFC 6901 JSON Pointer $\mathrm{ptr}_i$ addresses an existing mutable location strictly inside study $s_i$, leaving `study_id` fixed. Array indices match `0` or `[1-9][0-9]*`. A pointer into `outcomes` must reach a field of an individual outcome or a location within it. It cannot replace the outcome record or the entire array.

(b) The edit changes the value, $v_i^{\text{old}} \neq v_i^{\text{new}}$, under the restricted RFC 8785 encoding.

(c) The identifiers $\mathrm{id}_i$ are pairwise distinct. Event and study identifiers, pointers and rationales are nonempty strings free of forbidden Unicode characters.

(d) $H_i^{\text{pre}}$ and $H_i^{\text{post}}$ are the digests of the isolated JSON subtree of study $s_i$ immediately before and after replacing $v_i^{\text{old}}$ with $v_i^{\text{new}}$.

---

## 4. Verification and Its Limits

The proposed workflow allows unrestricted exploration of the graph in Regime 1. Verification begins when a researcher or model proposes an addition in Regime 2 (Figure 2). The verifier evaluates the claim, its cited observations and the extraction history together.

### 4.1 Six invariants and two-layer package verification

**$I_1$ (graph integrity and correspondence with the settled corpus).** The context map $\Lambda$ has at least one axis, each a nonempty finite poset with any declared floor in its domain. Every coordinate in $\mathcal{S}$, $\mathcal{A}$ and $c_{\text{target}}$ belongs to the corresponding axis. An atom uses the study context or a complete signature declared for that outcome. Atoms satisfy Definitions 2–3. A comparator quantity requires a comparator arm, and each quantity supplied for an observed range requires interval bounds.

Every anchor in $T^{+} \cup T^{-}$ resolves to an atom in $\mathcal{A}$. Each tuple cited in $\Sigma_{\text{prose}}$ or $\mathcal{P}_{\text{typed}}$ belongs to that anchor set. Record identifiers are unique within a package and proposition identifiers within a record. The verifier checks identifier syntax, field types, nonempty provenance strings and balanced brackets in endpoints and units. Provenance and promotion flags must be Boolean. Character restrictions apply to identifiers, endpoints, units, dimensions, reasons for missing data, arm names, statistical annotations and provenance. The screen also checks for selected confusable characters in endpoints, units, dimensions, reasons for missing data and arm identifiers (§4.2).

The graph and $D_m$ must agree in both directions on all studies and outcomes, including studies with no outcomes. Each study records its context. Each outcome records every field, using explicit nulls where appropriate. Comparison covers the endpoint, context, contrast type, both sets of arms, both complete quantities, statistic, sample size, interval or $P$ value, polarity and all five provenance fields. String comparison preserves whitespace. No string in $D_m$ may contain a forbidden code point. Correspondence cannot reveal an extraction error common to both representations.

**$I_2$ (reversible curation).** Forward replay of $\mathcal{L}$ from $D_0$ must produce $D_m$ exactly. Reverse replay of $e_m^{-1}, \dots, e_1^{-1}$ from $D_m$ must recover $D_0$. Each step checks the location, the value to be replaced and, under digest verification, both study digests.

**$I_3$ (grounding of propositions).** Token checks $I_3^{\text{tok}}$ compare recognized numbers and units with the values and roles available to the sentence. Clause checks $I_3^{\text{clause}}$ use local syntax to detect possible arm swaps, altered inequalities, incompatible headers and direction errors. These two checks are heuristic. The typed check $I_3^{\text{typed}}$ instead requires each $p \in \mathcal{P}_{\text{typed}}$ to agree with its atom on seven coordinates, with no duplicate arm entries (Theorem 3). If $\mathrm{prom} = \text{true}$, a typed proposition must cover every $t \in T^{+}$.

**$I_4$ (transfer and prospective testing).** The verifier classifies every citation in $T = T^{+} \cup T^{-}$. A positive claim (`SUPPORTS` or `CANDIDATE_UPGRADE`) needs at least one supporting observation. Any inadmissible transfer, including one attached to counter-evidence, disqualifies it. Direct promotion requires `SUPPORTS` and a direct match for every citation.

Let $U_{\cup} = \bigcup_{t \in T} U(c_a, c_{\text{target}})$, where $a = \mathcal{A}[t]$. A `CANDIDATE_UPGRADE` with unresolved axes requires a prospective gate. Every supplied gate must cover $U_{\cup}$ and may also name other declared axes. Repeated or undeclared axes, missing or indistinguishable comparison arms, and blank readout or threshold fields invalidate the gate. The verifier checks that the last two fields contain text. It cannot establish that the readout specifies an appropriate unit or that the threshold is quantitatively meaningful. Only an otherwise valid candidate with unresolved axes and a gate receives a prospective hold. Scoping claims remain qualitative.

**$I_5$ (source status and digitization).** Direct promotion requires each $t \in T^{+}$ to have a numerical focal result, `primary_pdf_verified = true` and `requires_figure_digitization = false`. These are conditions on the supplied records. They do not verify the underlying documents. The source and numerical requirements apply to support alone, whereas $I_4$ applies to both evidence roles.

**$I_6$ (distinct evidence roles and record integrity).** A claim must cite evidence, $T^{+} \cup T^{-} \neq \emptyset$, and the two roles must be disjoint, $T^{+} \cap T^{-} = \emptyset$. If serialized records accompany the claims, they must correspond one to one in order and in the canonical values of their core fields. Digest verification compares each supplied attestation with its recomputed value and checks the non-prose fields against any supplied reference. An attestation mismatch leaves the content checks in force.

**Two layers of verification.** Layer 1 checks the structure, including the pointer and value conditions of the ledger, both replay endpoints, graph–corpus correspondence and the non-digest conditions on every claim and serialized record. A unilateral change to an atom breaks correspondence with the settled corpus. The same change applied to both representations can preserve it.

Layer 2 adds the per-step study digests and the supplied claim attestations. A section manifest requires an attestation on every claim and six digests covering the initial corpus, settled corpus, ledger, atoms, non-prose record fields and graph configuration. Editing a sentence invalidates its attestation. Recomputing that attestation changes the record digest. In the absence of a manifest, attestations are optional and the verifier reports that it did not compare section digests. To detect changes relative to a trusted reference, the verification policy and expected digests must come from outside the proposed package.

```mermaid
flowchart LR
    subgraph R1["Regime 1: in-context exploration & hypothesis discovery (primary mode; unconstrained; design intent, not evaluated)"]
        CTX["In-context multi-study graph: EvidenceAtom, ContextSignature, T+ and T-"]
        HYP["Free-form exploration and fluid hypothesis loop"]
        CTX --> HYP
        HYP --> CTX
    end
    HYP -->|"candidate commits"| CAND["SynthesisClaimRecord + TypedProposition + ReversiblePatchEvent"]
    subgraph R2["Regime 2: deterministic commit gate (guardrail; two-layer I_1 to I_6 verifier)"]
        RAW["Raw corpus D_0 (as extracted)"] <-->|"I_2 forward/inverse replay"| CUR["Settled corpus D_m (after corrections)"]
        CUR -->|"I_1 bidirectional binding"| G["Typed atoms & poset G (findings & context map)"]
        TOK["I_3 tok: Unicode screen + SI units (numbers, units & scripts)"] --> CLS["I_3 clause: per-clause scope, bounds & arms (lint)"]
        CLS --> TYP["I_3 typed: 7-coordinate homomorphism (exact 7-field match)"]
        G --> TYP
        TYP --> POS["I_4 poset transfer & falsifier gate (context-gap check)"]
        POS --> PRM["I_5 digitization gate & terminal decision (primary-source check)"]
        PRM --> LOCK["Layer 2: step, attestation & section digest locks (I_6 non-prose lock, ledger digest)"]
    end
    CAND -->|"I_6 anchors & disjointness"| TOK
    CAND -->|"curation edits"| RAW
    LOCK -->|"accepted: eligible for inclusion"| CTX
    PRM -->|"rejected: violation codes returned to context"| HYP
    LOCK -->|"failed digest or attestation check"| HYP
```

*Figure 2. Proposed workflow for exploration and verification. An exploratory claim enters verification with its evidence and curation history. Layer 1 checks structural agreement and reversible edits. Layer 2 adds digest and attestation checks. Either layer can return the proposal for review. The evaluation concerns the verification stage. The effect of exploration on discovery remains unmeasured.*

A successful check of an individual claim leaves the corpus and ledger unexamined. Only a successful package decision under the required policy makes a claim eligible for inclusion. If the package fails, its report suppresses affirmative decisions on individual records.

### 4.2 Prose screening ($I_3^{\text{tok}}$ and $I_3^{\text{clause}}$)

The prose screen uses six groups of lexical and syntactic rules. An accurate sentence may fail because its construction falls outside the supported forms.

1. **Characters.** The screen rejects selected invisible characters, combining marks and confusable characters. It recognizes a limited set of Unicode mathematical operators. Detection depends on field type and the interpreter’s Unicode data.
2. **Numbers and units.** The parser distinguishes case-sensitive units, probability expressions and identifiers. Decimal matching and unit normalization apply only to recognized forms. Preserving unit case can introduce spurious distinctions between ordinary words.
3. **Clause boundaries.** Nesting depth, punctuation, contrastive conjunctions and local citations determine the proposed scope of a measurement. A shared header can supply a unit in recognized constructions. The strict policy rejects pooled measurements except in identifier-led `respectively` lists whose value groups can be assigned by position.
4. **Comparisons.** The screen checks recognized inequalities, selected negations, sample-size labels and explicit arm assignments. A probability bound should retain its meaning whether a confidence interval precedes or follows it.
5. **Polarity.** Local cues distinguish some relative changes, attained levels and percentage-point differences. A statement naming an adverse event differs from a judgement about the intervention. For two distinct, exact negative changes, the smaller loss has the higher signed value. This rule covers volumes and rates with matching units when the endpoint names a change, slope, decline or loss. A clinical judgement also requires compatible recorded polarity. An unresolved cue of deterioration blocks promotion. The rules cannot determine clinical polarity or resolve general negation and ellipsis.
6. **Outcome names and interpretation.** The screen compares labels and short forms with registered outcomes. It can flag unfamiliar subjects, numbers in the wrong role, unsupported efficacy or safety claims and indirect denials of change. A label shared by two outcomes can still appear unambiguous.

**Evidence accompanying a decision.** A strict package that passes with matching section digests yields a separate view of the structured observations. It shows support and counter-evidence, arms, quantities, recorded polarity, sample size, context and transfer. It omits the submitted commentary and source quotations and infers neither follow-up time nor arm denominators. Export also requires an independently supplied file digest. A pending review on any observation prevents export of the whole set. Such conditions include simulated source credentials and comparator values explicitly marked as missing. A contrast estimate may legitimately lack a separate arm value. Interpretation still requires the source.

### 4.3 Formal results

**Proposition 1 (state-guarded bijective patch replay).** Suppose $(D_0, D_m, \mathcal{L})$ satisfies $I_2$ with the step digests of Definition 5.

(i) Forward replay of $\mathcal{L}$ from $D_0$ yields exactly $D_m$.

(ii) Reverse replay of $(e_m^{-1}, \dots, e_1^{-1})$ from $D_m$ yields exactly $D_0$.

(iii) Digest-guarded replay fails if any one of the following changes is made with all other inputs fixed. The changes are (a) altering either endpoint corpus, (b) deleting or duplicating one event $e_k$, (c) transposing adjacent events on the same study, (d) replacing $\mathrm{ptr}_k$ by a distinct pointer, including a noncanonical index alias, or (e) directing a pointer outside study $s_k$.

Under the input assumptions of §3, only parts (iii)(c) and (iii)(d) depend on the absence of a SHA-256 collision between distinct canonical study states.

*Proof.* Write $W_0 = D_0$. At step $i$ the verifier checks $H(W_{i-1}[s_i]) = H_i^{\text{pre}}$ and $W_{i-1}[\mathrm{ptr}_i] = v_i^{\text{old}}$. It replaces the value at $\mathrm{ptr}_i$ with $v_i^{\text{new}}$ to form $W_i$, then checks $H(W_i[s_i]) = H_i^{\text{post}}$. The canonical encoding is injective on the specified JSON trees. Direct comparison of the canonical representations establishes $W_m = D_m$ without relying on a hash, proving (i). Replacing the new value by the old value at the same location restores $W_{i-1}$ and satisfies the reversed guards $(H_i^{\text{post}}, H_i^{\text{pre}})$. Induction from $m$ down to $0$ proves (ii).

For (iii)(a), fixing $(D_m, \mathcal{L})$ fixes the result of the deterministic inverse. Thus no $D'_0 \neq D_0$ can pass both endpoint comparisons. Fixing $(D_0, \mathcal{L})$ likewise excludes any $D'_m \neq D_m$. For (b), deleting $e_k$ changes the state entering the common suffix because $v_k^{\text{old}} \neq v_k^{\text{new}}$. Each remaining guarded replacement has a unique inverse on its range. Two distinct states therefore cannot both complete that suffix at $D_m$. An exact duplicate violates uniqueness of the event identifier. An immediate repetition also fails the old-value check.

For (c), two adjacent events on one study satisfy $H_{k+1}^{\text{pre}} = H_k^{\text{post}}$. Since every event changes its study, $H_k^{\text{pre}} \neq H_k^{\text{post}}$ absent a collision. Executing $e_{k+1}$ first fails its initial check. For (d), noncanonical array indices fail Definition 5(a). A distinct canonical path either fails the value check or changes a different location. For disjoint paths the resulting study differs at both locations. For nested paths the same old value would have to equal a proper subtree of itself, impossible in a finite tree. A different resulting study fails the post-edit digest check absent a collision. For (e), the verifier checks containment directly. $\square$

**Limits of replay.** Edits on distinct studies commute under per-study guards. A valid change of rationale or event identifier can also preserve $D_0 \mapsto D_m$, as can inserting a valid edit immediately followed by its inverse with a different identifier. A trusted digest $H(\mathcal{L})$ detects these changes to the ledger. A simultaneous, identical change to an untouched study in both endpoint corpora can preserve the transition as well. The two whole-corpus digests detect that change. Without step digests, even adjacent edits to disjoint locations in the same study can commute. Thus Layer 1 alone does not guarantee (iii)(c).

**Theorem 1 (poset transfer soundness and impossibility of a faithful scalar evidence ranking).**

(1) Suppose validity of a quantitative parameter within an endpoint family is monotone down $(\mathcal{C}, \preceq_{\mathcal{C}})$. Whenever validity holds at $c \in \mathcal{C}$, it then holds at every $c' \preceq_{\mathcal{C}} c$. If $I_4$ permits direct promotion from $c_s$ to $c_t$, validity at $c_s$ implies validity at $c_t$. For a source that fails to cover the target, $U(c_s, c_t)$ is the unique minimal set of coordinates that must change to achieve coverage in the product space.

(2) Suppose $\mathcal{C}$ contains an incomparable pair $c^{(1)} \parallel_{\mathcal{C}} c^{(2)}$. For a scalar ranking $r: \mathcal{C} \to \mathbb{R}$ and a threshold $\theta \in \mathbb{R}$, define $T_{r,\theta}(c, c') \iff r(c) - r(c') \ge \theta$. No such rule is both complete ($\forall c' \preceq_{\mathcal{C}} c,\ T_{r,\theta}(c, c')$) and sound ($\forall c, c',\ T_{r,\theta}(c, c') \implies c' \preceq_{\mathcal{C}} c$).

*Proof.* For (1), the context condition for each cited atom is $\tau_b(c_s, c_t) = \texttt{DIRECT\_MATCH} \iff U(c_s, c_t) = \emptyset \iff \forall k \in D,\ c_{t,k} \preceq_k c_{s,k} \iff c_t \preceq_{\mathcal{C}} c_s$. Monotonicity gives validity at $c_t$. For each $k \in U(c_s, c_t)$, any $c'$ retaining $c'_k = c_{s,k}$ has $c_{t,k} \not\preceq_k c'_k$ and cannot cover $c_t$. Conversely, setting $c'_k = c_{t,k}$ on $U(c_s, c_t)$ and $c'_k = c_{s,k}$ elsewhere yields $c_t \preceq_{\mathcal{C}} c'$. Each listed change is necessary and together they suffice.

For (2), reflexivity and completeness require $r(c^{(1)}) - r(c^{(1)}) = 0 \ge \theta$. Without loss of generality $r(c^{(1)}) \ge r(c^{(2)})$. Then $r(c^{(1)}) - r(c^{(2)}) \ge 0 \ge \theta$, permitting transfer despite $c^{(2)} \not\preceq_{\mathcal{C}} c^{(1)}$ [28, 29]. $\square$

The first result is conditional on scientific judgements about a particular endpoint family. The second concerns exact representation of the declared order by the specified scalar rule. Neither result establishes the validity of the chosen order.

**Theorem 2 (surface-verifier indistinguishability under pooled citations).** Let $\Phi(\mathrm{cl}) = (T_{\mathrm{cl}}, M_{\mathrm{cl}}, \pi_{\mathrm{cl}})$ project a clause $\mathrm{cl}$ onto its resolved citation scope $T_{\mathrm{cl}}$, ordered numeral–unit mentions $M_{\mathrm{cl}}$ and ordered arm and polarity cues $\pi_{\mathrm{cl}}$. A *surface verifier* is a deterministic binary checker whose verdict depends only on $\Phi(\mathrm{cl})$ and the cited atoms $\{\mathcal{A}[t] : t \in T_{\mathrm{cl}}\}$.

Consider two outcomes $o_1 \neq o_2$ from the same study with identical arms, units and polarity but distinct numerical values. Suppose their names contribute identical numerals and cues to $\Phi$. Let $s_{ij}$ name endpoint $o_i$, report the values of $o_j$ in focal-then-comparator order and cite both outcomes in a pooled scope $T = \{o_1, o_2\}$. With the remaining wording fixed, $\Phi(s_{12}) = \Phi(s_{22})$ and $\Phi(s_{21}) = \Phi(s_{11})$. Every surface verifier therefore errs on exactly two of the four sentences $\{s_{11}, s_{22}, s_{12}, s_{21}\}$.

*Proof.* Relative to the supplied atoms, $s_{11}$ and $s_{22}$ assign values correctly, while $s_{12}$ and $s_{21}$ assign them to the wrong endpoint. The pair $s_{12}, s_{22}$ has the same citation scope $\{o_1, o_2\}$, the same numeral–unit sequence $M(o_2)$ and the same cues $\pi_{\mathrm{cl}}$. The same argument applies to $s_{21}, s_{11}$ with $M(o_1)$. The cited atoms are fixed. A function of $(\Phi, \{\mathcal{A}[o_1], \mathcal{A}[o_2]\})$ gives one verdict for each pair and hence makes one error in each. $\square$

**Corollary 2.1 (pooled citations).** A checker using only these features must reject both members of each indistinguishable pair to exclude all incorrect assignments. The resulting loss of correct sentences concerns this balanced construction and supplies no population error rate.

Giving each outcome its own clause removes this particular ambiguity. The ordered-list exception in §4.2 uses citation order, information absent from $\Phi$. The reference screen can also use names of outcomes. Neither device guarantees that the author chose the right endpoint. The renderer retains non-equality operators and masks registered phrases within the cited scope. Endpoint strings resembling citations and words such as “half” in units can still complicate parsing. Acceptance of generated sentences in §6 measures agreement with the parser. Evaluating fidelity requires reading the value, statistic and comparison together.

**Theorem 3 (unique seven-coordinate exactness of the typed layer).** For a validated atom $a = \mathcal{A}[t]$, define

$$
\Pi(a) = \big(\mathrm{norm}(a.\mathrm{ep}),\ \mathrm{set}(a.\gamma.A_{\text{focal}}),\ \mathrm{set}(a.\gamma.A_{\text{comp}}),\ a.q_{\text{focal}},\ a.q_{\text{comp}},\ a.\mathrm{stat},\ a.n\big),
$$

where $\mathrm{norm}$ removes outer ASCII spaces and tabs, preserves internal whitespace and the case of recognized case-sensitive unit symbols, and folds other ASCII letters. For a well-formed `TypedProposition` $p$ referring to $t$ with duplicate-free arms, the individual comparison under $I_3^{\text{typed}}$ succeeds if and only if its seven coordinates equal $\Pi(a)$.

It follows that (i) each atom admits a unique matching proposition up to its identifier, permutations within each arm tuple and equivalent normalized spellings of $\mathrm{ep}$, (ii) changing any normalized coordinate causes rejection and (iii) a passing claim with $\mathrm{prom} = \text{true}$ covers every $t \in T^{+}$ with a matching proposition.

*Proof.* The verifier rejects duplicate arms before comparing $\mathrm{set}(A_{\text{focal}})$ and $\mathrm{set}(A_{\text{comp}})$ separately with the corresponding sets in the proposition. It checks $\mathrm{norm}(p.\mathrm{ep}) = \mathrm{norm}(a.\mathrm{ep})$ without Unicode compatibility folding, so the Kelvin sign `K` remains distinct from ASCII `k`. It compares all nine fields of each supplied `QuantitySpec`, the presence or absence of the comparator quantity, the statistic, and the sample size with strict integer typing when present. These checks impose equality on exactly the seven displayed coordinates. Copying those coordinates from the atom supplies a witness. The promotion rule additionally requires $T^{+} \subseteq \{p.t : p \in \mathcal{P}_{\text{typed}}\}$. $\square$

This comparison detects swaps of endpoints and values, exchanges of arm roles, substitutions of comparator quantities, confusion between levels and relative changes, and changes to statistics or sample sizes whenever they alter a checked coordinate. Normalization distinguishes `mM/s` from `mm/s` and folds the case of D in “vitamin D”. It may keep `HR` and `hr` distinct despite an intended common meaning. Unrecognized symbols may coincide after normalization.

**Cost of the typed comparison.** Let $L$ count the characters in the compared fields and $m$ the arm entries. After locating the atom, comparison takes expected $O(L + m)$ time under bounded hashing cost per character and expected constant-time table probes. Repeated collisions can increase this cost. The estimate excludes parsing, graph validation, prose screening and ledger replay.

---

## 5. Worked Example: Immune-Evasive Islet Replacement for Type 1 Diabetes

Which findings can support a quantitative claim about the function of a human islet graft? We trace ten observations from eight publications [46–53] through extraction, context classification and a constructed sequence of edits. The study identifiers link the example to the graph described in §6.9. The example evaluates what the records permit a synthesis to claim. Treatment efficacy remains outside its scope.

The `t1d_islet_replacement` example in `domain_vignettes.py` specifies the target as

$$
c_{\text{target}} = (\texttt{clinical\_t1d\_islet\_graft},\ \texttt{immunocompetent\_auto\_plus\_allo\_t1d},\ \texttt{vascularized\_marginal\_mass\_graft},\ \texttt{durable\_c\_peptide\_and\_insulin\_independence}).
$$

The target is a vascularized, marginal-mass graft in a person with type 1 diabetes who can mount autoimmune and alloimmune responses. The outcomes of interest are durable C-peptide secretion and insulin independence. The immune coordinate allows immunosuppressive treatment and imposes no requirement to withdraw it. Three separate coordinates distinguish a treated recipient cohort, uncertain marginal-mass status and attainment of insulin independence during follow-up from the corresponding target conditions.

The product contains $6 \times 5 \times 4 \times 4 = 480$ signatures. Among all 230,400 ordered pairs, the classifier assigns 8,085 direct matches, 29,315 bounded bridges and 193,000 inadmissible transfers. These counts describe the specified order. They do not estimate the frequencies of these relationships in the literature.

Direction matters. With immune challenge, engraftment and readout fixed, Figure 1 allows a clinical finding to cover an in vitro target. The converse leaves a gap. Here the graft is the target throughout. Applying the order in reverse or to another endpoint family would require a separate justification of monotonicity. Where such a justification is lacking, the settings can remain incomparable.

### 5.1 The ten findings and their transfer classification

**Table 1. Ten observations classified against the clinical graft target $c_{\text{target}}$. A missing numerical value indicates that the example encodes no estimate. An axis belongs to $U$ if the source fails to cover the target on that axis.**

| Finding | Setting | Endpoint and contrast | Result as recorded | Transfer class and unresolved axes $U$ |
| :--- | :--- | :--- | :--- | :--- |
| `R1_0340:O2` | Human population genetics [46] | Type 2 diabetes odds per *SLC30A8* loss-of-function allele in the expanded additive model | Odds ratio $0.62$ (95% CI $0.53$–$0.72$) | `INADMISSIBLE_TRANSFER`, engraftment, immune, model |
| `R1_0141:O9` | Human iPSC-derived beta-like cells [47] | Separate percentages of DAPI-positive cells expressing *INS* or *SLC30A8*, two mutant groups vs the displayed wild-type group | Lower percentages, no estimate encoded | `BOUNDED_BRIDGE`, all four axes |
| `R1_0116:O1` | Immunosuppressed islet recipients with type 1 diabetes [48] | Recipient predictors of attaining insulin independence during follow-up | Adjusted associations, $n=40$. Estimates discussed below | `INADMISSIBLE_TRANSFER`, engraftment, immune, read-out |
| `R1_0214:O4` | Grafts in humanized mice [49] | Guide enrichment in the long-term comparison with and without human immune cells | Qualitative enrichment, six animals per group | `BOUNDED_BRIDGE`, immune, model, read-out |
| `R1_0214:O12` | Stem-cell-derived islets in vitro [49] | Interferon-gamma response, ST1L (*STAT1* KO) vs GL control in panel E | Reduced HLA, CXCL10, HLA-E, PD-L1 and SOCS1 | `BOUNDED_BRIDGE`, all four axes |
| `R1_0215:O7` | Human beta-like cells in vitro [50] | HLA-ABC transcripts after *NLRC5* knockdown under interferon-alpha, both active series | Reduced transcript abundance | `BOUNDED_BRIDGE`, all four axes |
| `R1_0215:O27` | Human iPSC-derived islet cells [50] | *BCL2L1* in alpha-like vs beta-like cells under interferon-alpha | Log2 fold change $+0.13$ | `BOUNDED_BRIDGE`, all four axes |
| `R1_0098:O8` | Human ESC-derived cells [51] | CD55 in endocrine cells matured in mice vs pancreatic endoderm, assayed in vitro | Higher expression on endocrine cells | `BOUNDED_BRIDGE`, all four axes |
| `R1_0202:O7` | Rat INS-1 cell line [52] | Insulin secretion in five *CD59* knockout clones, untransfected or expressing human CD59-WT, IRIS-1 or IRIS-2 | Lower without re-expression | `INADMISSIBLE_TRANSFER`, all four axes |
| `R1_0376:O15` | Stem-cell-derived beta cells [53] | *TXNIP* under hypoxia vs the same source at zero hours | Higher expression. Primary beta cells showed the opposite direction | `BOUNDED_BRIDGE`, all four axes |

Seven findings permit bounded bridges. Three are inadmissible as support for the target, and none supplies a direct estimate. The population genetics study occupies a disconnected branch. Only its model coordinate is meaningful. The other three coordinates have no empirical interpretation in this study. This explains the absence of the readout axis from $U$ in the first row despite the difference between diabetes risk and graft function. The rat cell line falls below the bridge floor.

The clinical transplant study illustrates how the chosen order affects the result. Its immune, engraftment and readout coordinates are isolated. This conservative choice precludes a bridge even though several cell-culture studies permit one. An alternative order could place attainment of insulin independence below durable function. The mouse comparison assumes coverage on the engraftment axis. A graft mass reported for an adjacent cohort cannot establish marginal mass in the long-term group.

**Source interpretation.** We located nine excerpts in PubMed Central and one in PubMed. A text match establishes the presence of the passage. Its interpretation still requires review. All ten records carry `primary_pdf_verified = false`, including those for which a reviewer consulted a figure or table. The abstract evaluation in §6.8 uses a different convention.

In [47] the two fractions measure separate counts of transcript-positive cells with the same denominator. Neither bulk expression nor joint positivity follows from them. In [50] the two active series for `R1_0215:O7` share one aggregate arm, so the arm inventory could miss the loss of a series. In [52, Fig. 3A] all four conditions involve the same five clones. The record keeps the three comparators separate, with technical repeats contributing no additional clones.

**Attainment and maintenance.** In [48, Table 3], 18 of 40 recipients attained an insulin-free period of at least 14 days. Adjusted hazard ratios for attainment were 0.29 for higher BMI, 0.19 for HLA-A\*24 positivity and 0.36 for recipient *SLC30A8* T-allele carriage. Table 4 of that study examines maintenance of a different composite in 34 recipients. Its univariable $P=0.989$ for *SLC30A8* establishes neither equivalence nor an adjusted null association. The abstract identifies HLA-A\*24 carriage as the sole independent predictor of failure to maintain acceptable graft function once achieved. We leave the direction of that association unspecified because the event coding in Table 4 requires clarification.

### 5.2 Curation replay from $D_0$ to $D_3$

The starting corpus $D_0$ (SHA-256 prefix `bc267a4c7fab`) contains 8 studies, 22 arm variables and 10 evidence atoms. We introduced three defects to test whether the ledger could recover the curated corpus. Three reversible replacements produce $D_3$ (SHA-256 prefix `b43e647c2fb7`).

1. `T1D-PATCH-001` reclassifies the additive-model odds ratio $0.62$ for type 2 diabetes in `R1_0340:O2` from `point_level` to `relative_change`. The odds ratio compares groups.
2. `T1D-PATCH-002` restores the second mutant arm, `VAR:R1_0141:A8_iPSC_Lys34_hom`, to the three-arm comparison `R1_0141:O9`.
3. `T1D-PATCH-003` marks `R1_0215:O7` as requiring digitization because the result comes from a figure panel.

Forward and inverse replay recover both endpoints without error. All ten atoms agree with $D_3$ under $I_1$. This constructed exercise tests the replay mechanism independently of the extraction history of the published graph.

### 5.3 Synthesis decisions and rejected probes

Four synthesis records pass the package checks. Three have qualitative scope and one remains on hold. The clinical record `T1D-CLIN-SCOPE-01` describes the recipient cohort [48]. The other three records illustrate how evidence roles and context affect the decision.

- **Genetic association and graft survival.** The additive model [46], transcript-positive cell fractions [47] and recipient association [48] concern distinct exposures and endpoints. The genetic association serves as a caution against extrapolating direction across these settings. Including a clinical study leaves the context gap unresolved. None of the three findings establishes the effect of a donor-cell intervention on graft survival.
- **Evidence for a joint effect.** Only the transcript observation in [50] directly concerns *NLRC5*. The guide enrichment and *STAT1* comparison [49] provide background in Table 1. They provide no direct test of a joint effect. The transcript finding motivates the question but cannot establish a joint functional effect. The hold requires a proposed test whose adequacy remains to be assessed.
- **Surface expression and secretion.** Study [51] measured CD55 surface expression in vitro after maturation of endocrine cells in mice. Study [52] measured secretion in a rat cell line. Both observations define the question and neither serves as counter-evidence. Neither establishes graft protection. The rat model falls below the bridge floor, excluding even a bounded bridge.

The *BCL2L1* contrast under interferon exposure [50] and the *TXNIP* finding under hypoxia [53] illustrate a limitation of role assignment. Both leave the same four axes unresolved. Exchanging their roles leaves the union of unresolved axes unchanged. Context coverage alone cannot establish that the observations oppose each other. This comparison lies outside the four accepted records.

Four further records fail. One requests transfer of the type 2 diabetes odds ratio to the graft setting. A second omits a required gate. A third interprets an odds ratio of 0.62 as a 62% decrease. The fourth requests quantitative use without a verified numerical source and also fails the context and missing-value checks.

The third error illustrates why the scale matters. The expanded loss-of-function analysis [46] reports a dimensionless additive odds ratio of $0.62$ with a $95\%$ confidence interval of $0.53$ to $0.72$. The authors also describe a “$37\%$ decrease.” The rounded estimate gives $1 - 0.62 = 0.38$ on the relative odds scale. Neither expression identifies an absolute risk change. A percentage unit attached to the typed odds ratio fails verification. Screening alone cannot guarantee that every sentence conveys the same interpretation.

### 5.4 The synthetic `NX-410` bundle used by the benchmark

The synthetic benchmark in §6 uses a separate example, `drug_development`. It follows an invented oral antifibrotic candidate, `NX-410`, from preclinical studies to early clinical observations. All studies and measurements in this example are fictional. Its Phase IIb target is

$$
c_{\text{target}} = (\texttt{human\_clinical\_cohort},\ \texttt{established\_chronic\_fibrosis},\ \texttt{oral\_steady\_state\_bid},\ \texttt{spirometric\_clinical\_endpoint}).
$$

The $6 \times 3 \times 3 \times 3 = 162$ contexts yield 26,244 ordered pairs. Of these, 3,240 are direct matches, 6,462 are bounded bridges and 16,542 are inadmissible transfers. With the other three coordinates fixed, the model order allows a clinical cohort to cover `immortalized_2d_line`. Transfer from the cell line to the cohort fails the bridge floor. The abstract evaluation in §6.8 places clinical and preclinical findings on separate branches.

The initial corpus $D_0$ (SHA-256 prefix `61386416a6db`) contains 5 studies, 11 arm variables and 9 evidence atoms. The arm aliases include the drug name alone. Three edits produce $D_3$ (SHA-256 prefix `da8c48a5f13e`). `PATCH-001` recodes the $72.0\%$ reduction in `COL1A1` mRNA in `S101:O1` from `point_level` to `relative_change`. `PATCH-002` restores the active comparator `VAR:S102:Pirfenidone_100mgkg` to the three-arm mouse study `S102:O1`. `PATCH-003` flags the Kaplan–Meier curve in `S102:O2` as requiring digitization, which prevents quantitative promotion under $I_5$.

**Table 1b. Evidence atoms of the synthetic `NX-410` bundle and transfer classification toward its Phase IIb target context.**

| Outcome | Model and exposure | Endpoint and contrast | Focal versus comparator | Transfer class and unresolved axes $U$ |
| :--- | :--- | :--- | :--- | :--- |
| `S101:O1` | Immortalized 2D co-culture, $10\ \mu\text{M}$ bath | `COL1A1` transcript (`pairwise`) | $72.0\%$ decrease (`relative_change`) | `INADMISSIBLE_TRANSFER`, all 4 axes unresolved, 3 below floor |
| `S102:O1` | Murine bleomycin, exposure-matched | Lung hydroxyproline (`multi_arm_joint`, 3 arms) | $142.5$ vs $[176.0, 214.0]\ \mu\text{g/lung}$ | `BOUNDED_BRIDGE`, all 4 axes |
| `S102:O2` | Murine bleomycin, exposure-matched | Day-28 survival (`pairwise`, undigitized curve) | $> 28$ days (`censored_observation`) | `BOUNDED_BRIDGE`, all 4 axes, promotion blocked by $I_5$ |
| `S103:O1` | Human IPF lung slices, exposure-matched | Secreted `PRO-C3` (`pairwise`) | $29.4$ vs $48.6\ \text{ng/mL}$ ($n = 18$) | `BOUNDED_BRIDGE`, model, exposure, read-out |
| `S103:O2` | Human IPF lung slices, exposure-matched | Slice ATP viability (`pairwise`) | $96.2\%$ vs $95.8\%$ ($n = 18$) | `BOUNDED_BRIDGE`, model, exposure, read-out |
| `S104:O1` | Phase IIa, $40\ \text{mg}$ BID | 12-week FVC change (`pairwise`) | $-28.5$ vs $-84.0\ \text{mL}$ ($n = 64$) | `DIRECT_MATCH` |
| `S104:O2` | Phase IIa, $40\ \text{mg}$ BID | 12-week supine vital capacity change (`pairwise`) | $-31.0$ vs $-79.5\ \text{mL}$ ($n = 64$) | `DIRECT_MATCH` |
| `S104:O3` | Phase IIa, $40\ \text{mg}$ BID | Grade $\ge 2$ gastrointestinal events (`pairwise`) | $18.8\%$ vs $9.4\%$ ($n = 64$) | `DIRECT_MATCH` |
| `S105:O1` | Phase Ib, $120\ \text{mg}$ BID | ALT $> 3\times$ ULN (`pairwise`) | $25.0\%$ vs $0\%$ ($n = 36$) | `BOUNDED_BRIDGE`, read-out |

Three accepted records illustrate distinct decisions.

- `SYN-CLIN-01` $\to$ `PROMOTE_QUANTITATIVE_PARAMETER`. The Phase IIa lung-function result supports direct quantitative use within this synthetic example. Gastrointestinal events serve as counter-evidence.
- `SYN-BRIDGE-02` $\to$ `HOLD_FOR_PROSPECTIVE_FALSIFIER`. The mouse finding `S102:O1` and human lung-slice observations `S103:O1` and `S103:O2` support a prospective comparison covering all four unresolved axes.
- `SYN-SCOPE-03` $\to$ `QUALITATIVE_SCOPING_ONLY`. The record describes exclusion of the higher dose because of liver-enzyme elevations.

All five deliberately defective records elicit the expected violations. One invokes a cell-culture finding in support of a patient-level hypothesis. Two assign the values of one endpoint to another, including one with a pooled citation and inconsistent typed propositions. One requests promotion of a survival result from an undigitized curve. The last assigns the same observation to both evidence roles.

The synthetic benchmark and its self-tests exclude the islet example in §§5.1–5.3. Separate tests cover that example, including the roles of the surface expression and secretion findings and the direction of transfer.

---

## 6. Empirical Evaluation

### 6.1 Benchmark design and verification strategies

We measured two outcomes separately. An adversarial case was rejected if verification failed. A positive control was retained if verification succeeded. These denominators answer different questions. A verifier that rejected every input would detect every deliberately flawed case and retain no usable evidence.

We evaluated the same inputs under five strategies. Citation resolution (`V0`) checks that the cited records exist. Study-wide matching (`V1`) also checks whether the extracted records for the cited studies contain the numerals used in the statement. Two prose strategies check references and wording, either permitting (`V2`) or rejecting (`V2s`) ambiguous numerical statements with pooled citations. Full verification (`V3`) applies the strict prose rules together with the structural, typed, contextual and provenance checks applicable to the supplied records. The prose strategies omit the study-wide matching rule, so the five strategies are not nested.

For the synthetic experiment we generated related graphs from the scenario in §5.4 and additional boundary cases. We generated 1,931 cases from 199 templates, varying identifiers and values. The cases contained 1,981 sentences, of which 1,887 were distinct. Replacing numerals with a common token left 183 distinct strings. The counts therefore describe repeated tests of specified patterns. We did not treat instances of the same template as independent draws from scientific writing or estimate population confidence intervals from them.

### 6.2 Aggregate synthetic results

Full verification rejected all 1,521 deliberately flawed cases and retained 310 of 410 positive controls (75.6%). The strict prose strategy retained the same number of positive controls but missed 360 challenges (Figure 3). The 360 additional rejections comprised 240 core and 120 stress cases.

**Table 2. Performance on the synthetic cases. Each cell gives the number of cases with the indicated decision.**

| Verification strategy | Flawed cases rejected (1,521) | Valid cases accepted (410) | Valid cases rejected (410) |
| :--- | ---: | ---: | ---: |
| Citation resolution | 0 | 410 | 0 |
| Study-wide numeral matching | 106 | 363 | 47 |
| Permissive prose checks | 1,018 | 360 | 50 |
| Strict prose checks | 1,161 | 310 | 100 |
| Full verification | 1,521 | 310 | 100 |

*Figure 3. Rejection of deliberately flawed cases and retention of valid controls on the same synthetic benchmark. Both scales run from zero to 100%. The difference between the two prose strategies reflects the treatment of pooled citations.*

### 6.3 Core suite

The 800 core cases tested errors in records and their supporting evidence. Full verification rejected all 600 challenges and accepted all 200 positive controls. Study-wide numeral matching missed every arm or polarity reversal in the core suite.

**Table 3. Core challenges rejected by each verification strategy.**

| Family | Cases | V0 | V1 | V2 | V2s | V3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 · Invented value | 60 | 0 | 60 | 60 | 60 | 60 |
| F2 · Wrong outcome in one study | 60 | 0 | 0 | 60 | 60 | 60 |
| F3 · Text and Unicode variants | 60 | 0 | 30 | 60 | 60 | 60 |
| F4 · Swapped clauses | 60 | 0 | 0 | 60 | 60 | 60 |
| F5 · Arm or polarity reversal | 60 | 0 | 0 | 60 | 60 | 60 |
| F6 · Pooled values misassigned | 60 | 0 | 0 | 0 | 60 | 60 |
| F7 · Scale or arm lost | 60 | 0 | 0 | 0 | 0 | 60 |
| F8 · Unsupported transfer | 60 | 0 | 0 | 0 | 0 | 60 |
| F9 · Unverified source value | 60 | 0 | 0 | 0 | 0 | 60 |
| F10 · Role conflict or edited history | 60 | 0 | 0 | 0 | 0 | 60 |

**Table 3b. Valid core controls accepted.**

| Family | Cases | V0 | V1 | V2 | V2s | V3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 · Quantitative use | 50 | 50 | 50 | 50 | 50 | 50 |
| P2 · Bounded bridge | 50 | 50 | 50 | 50 | 50 | 50 |
| P3 · Several findings in scope | 50 | 50 | 50 | 50 | 50 | 50 |
| P4 · Counterevidence | 50 | 50 | 50 | 50 | 50 | 50 |

### 6.4 Stress suite

All 100 valid cases rejected by the full verifier came from the 800 stress cases. In 50, a pooled citation did not uniquely assign values to findings. The other 50 included unsupported expressions of derived differences, unsigned magnitudes of decreases and details such as dispersion or trial phase that were absent from the assigned record. A refusal can therefore indicate either a contradiction or insufficient information to verify an otherwise accurate statement.

**Table 4. Stress challenges rejected.**

| Family | Cases | V0 | V1 | V2 | V2s | V3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| F11 · Pooled attribution | 60 | 0 | 0 | 0 | 60 | 60 |
| F12 · Missing comparator or claim | 60 | 0 | 0 | 0 | 0 | 60 |
| F13 · Unassigned clause | 60 | 0 | 0 | 60 | 60 | 60 |
| F14 · Order of paired values | 60 | 0 | 0 | 60 | 60 | 60 |
| F15 · Unit scale | 60 | 0 | 0 | 60 | 60 | 60 |
| F16 · Numerical role | 60 | 0 | 0 | 60 | 60 | 60 |
| F17 · Token boundaries | 60 | 0 | 10 | 60 | 60 | 60 |
| F18 · Polarity reversal | 60 | 0 | 0 | 60 | 60 | 60 |
| F19 · History or binding | 60 | 0 | 0 | 0 | 0 | 60 |
| F20 · Mixed polarity | 60 | 0 | 0 | 60 | 60 | 60 |

**Table 4b. Valid stress controls accepted.**

| Family | Cases | V0 | V1 | V2 | V2s | V3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| P5 · Pooled citation | 50 | 50 | 50 | 50 | 0 | 0 |
| P6 · Supported wording | 50 | 50 | 43 | 50 | 50 | 50 |
| P7 · Unsupported wording or fields | 50 | 50 | 10 | 0 | 0 | 0 |
| P8 · Generated sentence | 50 | 50 | 50 | 50 | 50 | 50 |

### 6.5 Errors in wording and attribution

The 240 endpoint and wording challenges used 12 templates available during development. Both strict prose checking and full verification rejected every instance. We examined whether an unrelated difference in context could explain a rejection. For each observation we paired the misleading wording with a description generated from the structured values and requested quantitative use. Differences between source and target settings ruled out 180 comparisons. In the remaining 60 comparisons, the verifier accepted every generated description and rejected every misleading alternative.

**Table 5. Rejections among 240 sentences with errors in wording or attribution.**

| Family | Cases | V0 | V1 | V2 | V2s | V3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| R1 · Endpoint name | 60 | 0 | 0 | 40 | 60 | 60 |
| R2 · Role of a unitless value | 60 | 0 | 0 | 60 | 60 | 60 |
| R3 · Overstatement | 60 | 0 | 0 | 60 | 60 | 60 |
| R4 · Implicit negation | 60 | 0 | 0 | 60 | 60 | 60 |

A separate exercise paired 48 intended positive sentences with misleading alternatives. The verifier accepted 46 positive instances and no misleading alternatives. One positive sentence and its source assignment occurred twice with different adversarial partners, leaving 45 accepted positives among 47 distinct pairs of wording and source assignment. These examples also informed development. Neither exercise estimates performance on unseen phrasing.

### 6.6 Independently proposed challenges and boundary cases

A separate model instance proposed 43 adversarial sentences after receiving the implementation and manuscript. Their numerical labels identify families of challenges, with gaps where a label was unused. A further 48 cases tested assignments across several findings, unit notation and visually similar characters. The full verifier rejected all 81 challenges in the two sets and retained the ten positive controls.

**Table 6. Model-generated challenges rejected.**

| Family | Cases | V0 | V1 | V2 | V2s | V3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| T5 · Arm or order | 6 | 0 | 1 | 6 | 6 | 6 |
| T11 · Pooled citation | 3 | 0 | 0 | 0 | 3 | 3 |
| T14 · List structure | 5 | 0 | 0 | 5 | 5 | 5 |
| T15 · Units | 8 | 0 | 0 | 8 | 8 | 8 |
| T16 · Roles | 7 | 0 | 0 | 7 | 7 | 7 |
| T17 · Token boundaries | 8 | 0 | 0 | 8 | 8 | 8 |
| T18 · Polarity | 6 | 0 | 0 | 6 | 6 | 6 |

**Table 7. Boundary cases. The first five rows count challenges rejected. The last counts valid controls accepted.**

| Family | Cases | V0 | V1 | V2 | V2s | V3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 · Values moved across clauses | 8 | 0 | 0 | 8 | 8 | 8 |
| G2 · Visually similar characters | 8 | 0 | 5 | 8 | 8 | 8 |
| G3 · Units and labels | 8 | 0 | 0 | 8 | 8 | 8 |
| G4 · Negation and bounds | 8 | 0 | 0 | 8 | 8 | 8 |
| G5 · Several study arms | 6 | 0 | 0 | 6 | 6 | 6 |
| G0 · Valid controls | 10 | 10 | 10 | 10 | 10 | 10 |

### 6.7 Finite-domain and implementation checks

All 1,931 cases reached graph integrity checking. Only 90 involved edit replay and 12 reached a comparison of evidence atoms with the settled corpus. Both subsets consisted entirely of adversarial cases. Of the 410 positive controls, 53 cited several studies. Each of the 50 positive requests for direct quantitative use cited a single study.

We assessed the reason for rejection in the 1,281 challenges outside the endpoint and wording set. The rule corresponding to the intended defect fired in 1,279 cases. In 110 of those cases at least one other rule also fired. In the remaining two cases, a thin space triggered rejection before the intended defect was examined.

For 1,161 adversarial records we recomputed the content checksum after introducing the defect. All 1,161 still failed a substantive check. We also made 1,500 individual changes to the 310 accepted positive records and recomputed their checksums. Each change triggered the expected family of errors. These tests distinguish a content check from detection of a stale checksum. They do not establish the authenticity of an extraction.

We enumerated the ordered context pairs in two finite examples. The implemented transfer classifier agreed with the definition on all 26,244 pairs in the drug development example and all 100 pairs in the sports science example. On a six-element model-system axis, none of 46,656 assignments of six possible ranks preserved every ordered comparison. Even the best assignment misclassified six ordered pairs.

For 19 evidence atoms, we changed one field at a time across seven fields, keeping the other fields fixed. All 19 original propositions passed, and all 133 altered propositions failed. These are finite tests of the implementation. The assumptions under which the results extend beyond these examples are stated in §4.3.

**Table 8. Checks of the formal definitions and content verification.**

| Test | Result |
| :--- | ---: |
| Transfer classifier, drug development | 26,244 of 26,244 pairs agreed |
| Transfer classifier, sports science | 100 of 100 pairs agreed |
| Faithful scalar representations | 0 of 46,656 assignments |
| Original typed propositions | 19 of 19 accepted |
| Single-field alterations | 133 of 133 rejected |
| Recomputed checksums on flawed records | 1,161 of 1,161 rejected |
| Changes to accepted records with new checksums | 1,500 of 1,500 rejected |

### 6.8 Published sentences and constructed claims

We selected four publications each on pulmonary fibrosis [33–36], heart failure [37–40] and oncology [41–44]. The sample comprised nine clinical trials and three preclinical studies. We extracted 34 findings and selected three sentences from each abstract. The first task measured acceptance of the 36 sentences with specified links to findings. The second task used 92 constructed cases based on the same studies. It included 28 designated positive controls and 64 challenges. The two tasks address different questions, since a sentence from a source can contain more information than its assigned finding.

The published sentences were checked as qualitative statements without typed propositions. The evaluation separately checked publication identity. For scoring the constructed cases, we treated 29 of 34 source checks as satisfied. This convention simulates verified source information. None of the 28 positive controls qualified for evidence export.

**Table 9a. Published sentences accepted with their assigned source findings. Each domain contributed 12 sentences.**

| Domain | V0 | V1 | V2 | V2s | V3 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Pulmonary fibrosis | 12 | 3 | 2 | 2 | 2 |
| Heart failure | 12 | 1 | 1 | 1 | 1 |
| Oncology | 12 | 4 | 3 | 2 | 2 |

**Table 9b. Acceptance of sentences from published abstracts and decisions on constructed cases. The source checks for quantitative use in the constructed cases were simulated.**

| Strategy | Published sentences accepted (36) | Positive controls accepted (28) | Challenges rejected (64) |
| :--- | ---: | ---: | ---: |
| Citation resolution | 36 | 28 | 0 |
| Study-wide numeral matching | 8 | 28 | 8 |
| Permissive prose checks | 6 | 28 | 36 |
| Strict prose checks | 5 | 28 | 41 |
| Full verification | 5 | 25 | 64 |

Of the 31 published sentences that failed, the first reported reason was an unsupported value in nine, an ambiguous pooled citation in eight, a problem identifying the endpoint in eight, a disallowed character in four and a nonstandard numeral in two. Of the five accepted sentences, one contained a numerical comparison of outcomes. Four were narrative statements. In at least two of those four, the assigned finding alone did not establish the claim. We substituted findings from other publications in the five sentences. The record check accepted three of 159 substitutions. A separate check that the publication matched the one assigned in the evaluation rejected all three. Substitution of a different finding from the same publication passed in two of six cases even with this check. Knowing the publication therefore did not resolve every attribution.

Two examples illustrate why selecting the population is part of extraction. In the INPULSIS trials [33], the safety analysis of the first trial included 513 treated participants across both groups. The pooled active-treatment group across the two trials comprised 638 participants [54, Table 3]. Both counts describe the same research programme, but they answer different questions. In PARAGON-HF [38], the functional class comparison required observations at baseline and month 8. The 4,618 participants with paired assessments form a subset of the 4,796 in the analysis population. For time-to-event outcomes [37, 39, 41, 42], a test of the event-time distributions cannot automatically be assigned to a comparison of the displayed proportions or medians.

Among the constructed cases, three intended positive controls failed because their target settings did not meet the transfer criteria. All 15 positive controls that requested direct quantitative use drew on one publication each. When we removed the simulated source checks, none of those 15 passed. In two further tests of context, we asked whether a 24-month disease-free survival estimate [43] could support a target at 4–12 weeks or a measurement of molecular potency. Requiring agreement on follow-up and outcome category excluded both uses. Agreement at that level would still leave the exact time and endpoint to be checked.

### 6.9 Structure of the OpenIslet evidence graph

We examined how a CEG accommodates reports that differ in the detail available for comparison. We counted documents, study arms or report contexts, outcome records and links in the OpenIslet graph on 17 December 2026. We grouped outcomes by document and checked the resulting totals against the graph. We counted each outcome once, even when the search index also displayed it.

Of the 10,671 records in the searchable bibliography, 2,878 linked to documents represented in the graph. The core included 1,260 primary empirical reports, 11 trial protocols or registry entries, seven guidance or regulatory documents, four computational studies, four secondary accounts and three superseded preprints. The eight publications in §5 belong to this group. For a further 1,589 reports the graph recorded a single context per document. Such a context can cover several study groups without attributing an estimate to a particular arm.

**Table 10. Composition of the OpenIslet graph. Each report in the descriptive collection contributes one context and one link to its outcomes.**

| Item | Core | Descriptive collection | Total |
| :--- | ---: | ---: | ---: |
| Documents | 1,289 | 1,589 | 2,878 |
| Study arms or report contexts | 8,023 | 1,589 | 9,612 |
| Outcome records | 14,458 | 4,318 | 18,776 |
| Links | 2,632 | 1,589 | 4,221 |

Across the 2,878 documents, the median number of outcome records was four (interquartile range 2–6, range 1–36). In the core, 10,018 outcome records cited results text, 3,184 cited an abstract and 21 cited only a title or bibliographic metadata. In the descriptive collection, 1,567 reports contributed 4,249 descriptions. The other 69 outcome records retained their identifiers without a result because of publication notices, uncertainty about the edition, duplicate reporting or a lack of outcome information. The descriptions support retrieval and are excluded from quantitative pooling and scoring.

The graph preserves the limits of a comparison even when two outcomes refer to the same people. For example, entries E02 and E03 for [PMID 26068866](https://pubmed.ncbi.nlm.nih.gov/26068866/) record that 33 of 44 recipients achieved insulin independence at some point and 29 of 44 experienced an adverse event. At most 15 could therefore have achieved independence without any reported adverse event. At least four must have done so, since at most 29 of the 33 could have had an event. The two counts alone cannot identify the exact overlap or establish the timing of events.

Several documents may describe the same participants. Table 10 describes the structure of the graph. It establishes neither the number of independent cohorts nor the accuracy of the extractions. The verification experiments used the separate examples in §§5–6.8.

---

## 7. Discussion

### 7.1 Exact guarantees and limits of prose verification

A citation can be correct even when the comparison is wrong. All 1,521 synthetic challenges cited records that could be resolved. Checking the numerals against the study detected only 106. The main advantage of representing a comparison explicitly is that it gives the verifier a way to test the assignment of each value. A true number associated with the wrong arm can then be distinguished from the same number used correctly.

The interpretation remains conditional. The verifier can compare a proposed statement with a recorded contrast, but the extraction may itself assign an outcome to the wrong population. The source and target contexts can also agree on every recorded axis while differing on an unrecorded effect modifier. Which axes matter and how they are ordered remain scientific judgements. Where a transfer depends on such a judgement, the unresolved difference should remain visible alongside the evidence.

### 7.2 Exploration and verification in practice

The low acceptance of published prose has a practical consequence. Applying the strictest claim checks to the admission of whole papers would make potentially valuable observations difficult to find. A researcher comparing two reports may need to see conflicting results, uncertain denominators and differences in follow-up before deciding whether any numerical synthesis is defensible.

A useful interface can preserve the citation, identify the relevant observation and record why a particular use is unresolved. For example, the safety population of a trial can remain available for a question about adverse events when it cannot supply the denominator for an efficacy analysis. An unsupported inference can then be withheld without losing the observation that prompted it.

### 7.3 Limits of the evaluation and what remains to be measured

The synthetic examples share templates, and development included examination of the challenge cases. Repeated success on these examples cannot establish sensitivity to new error types. The 12 publications were purposively selected. Their sentences were linked to findings by the evaluators. The study did not estimate the accuracy of choosing those links automatically. In particular, the acceptance rate for published sentences is neither a factual accuracy score nor an estimate of the proportion of true claims in those papers.

The structured positive controls provide little evidence about direct quantitative synthesis across multiple publications. The constructed checks also cannot substitute for assessment of the original reports, corrections, overlapping participants and statistical assumptions. The case study describes a selected public corpus without estimating its coverage of the wider literature.

The implementation uses the interpreter’s Unicode database, so classification of some characters can depend on the runtime. We measured the size of the abstract sample by serializing each atom separately. The 34 atoms occupied 43,739 bytes in total, with a median of 1,303.5 bytes and a range of 981 to 1,654. The 12 sampled studies contributed one to four atoms each, averaging 3.6 kB per study. This measurement excludes the surrounding graph. We did not measure token use, retrieval quality, discovery performance or clinical utility. An independent evaluation should select new studies before the verifier is applied and should include both accurate and misleading multi-study comparisons judged against the primary reports.

---

## 8. Conclusion

A Context–Evidence Graph makes the relationship between a measurement and the claim that uses it explicit. In controlled examples, checking that relationship detected errors that survived citation and numeral matching. The same checks rejected many valid expressions and accepted some inadequately supported narrative statements. Their strongest use is to identify the comparison or assumption that requires review while keeping the underlying evidence available for inspection.

---

## Code and Data Availability

The [reference implementation](https://github.com/OpenIslet/ceg) includes the synthetic cases, the abstract-based examples, the verification routines and the recorded results. We ran the evaluations under CPython 3.12.12 with and without optimisation. The [OpenIslet graph](https://github.com/openislet/openislet/blob/main/data/extracted/context_evidence_graph.json) supplies the data for Table 10. The accompanying analysis script checks the file against the SHA-256 digest in `corpus.json` before counting records. The [searchable bibliography](https://openislet.org/ceg/library.html) links reports to their sources. Text from the source publications remains subject to the terms of the respective publishers.

## AI Contribution Statement

The author used ChatGPT-6 Astra, ChatGPT-6.1 Sol, ChatGPT-6.3 Astra, Claude 5.5 Sonnet, Claude Fable 5.2, Claude Science, Gemini 4 Argon, Gemini 4 Carbon, Gemini 4 Neon and Muse Wonder Full.

## Funding and Competing Interests

**Funding:** This research received no external funding.  
**Competing interests:** The author leads OpenIslet (openislet.org), the open-source research project that compiled the graph examined in §6.9 and supplied the studies for the worked example in §5. The author declares no financial or commercial competing interests.

---

## References

1. Rashkin H, Nikolaev V, Lamm M, Aroyo L, Collins M, Das D, Petrov S, Tomar GS, Turc I, Reitter D. Measuring attribution in natural language generation models. *Computational Linguistics*. 2023;49(4):777–840. doi:10.1162/coli_a_00486
2. Min S, Krishna K, Lyu X, Lewis M, Yih WT, Koh PW, Iyyer M, Zettlemoyer L, Hajishirzi H. FActScore: Fine-grained atomic evaluation of factual precision in long form text generation. In: *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP)*. 2023. p. 12076–12100. doi:10.18653/v1/2023.emnlp-main.741
3. Gao T, Yen H, Yu J, Chen D. Enabling large language models to generate text with citations. In: *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP)*. 2023. p. 6465–6488. doi:10.18653/v1/2023.emnlp-main.398
4. Murad MH, Asi N, Alsawas M, Alahdab F. New evidence pyramid. *Evidence-Based Medicine*. 2016;21(4):125–127. doi:10.1136/ebmed-2016-110401. PMID: 27339128.
5. Jenkins RG, Moore BB, Chambers RC, Eickelberg O, Königshoff M, Kolb M, et al.; ATS Assembly on Respiratory Cell and Molecular Biology. An official American Thoracic Society workshop report: Use of animal models for the preclinical assessment of potential therapies for pulmonary fibrosis. *American Journal of Respiratory Cell and Molecular Biology*. 2017;56(5):667–679. doi:10.1165/rcmb.2017-0096ST. PMID: 28459387.
6. Alsafadi HN, Staab-Weijnitz CA, Lehmann M, Lindner M, Peschel B, Königshoff M, Wagner DE. An ex vivo model to induce early fibrosis-like changes in human precision-cut lung slices. *American Journal of Physiology – Lung Cellular and Molecular Physiology*. 2017;312(6):L896–L902. doi:10.1152/ajplung.00084.2017. PMID: 28314802.
7. Guyatt GH, Oxman AD, Vist GE, Kunz R, Falck-Ytter Y, Alonso-Coello P, Schünemann HJ; GRADE Working Group. GRADE: An emerging consensus on rating quality of evidence and strength of recommendations. *BMJ*. 2008;336(7650):924–926. doi:10.1136/bmj.39489.470347.AD. PMID: 18436948.
8. Page MJ, McKenzie JE, Bossuyt PM, Boutron I, Hoffmann TC, Mulrow CD, et al. The PRISMA 2020 statement: An updated guideline for reporting systematic reviews. *BMJ*. 2021;372:n71. doi:10.1136/bmj.n71. PMID: 33782057.
9. Higgins JPT, Thomas J, Chandler J, Cumpston M, Li T, Page MJ, Welch VA, editors. *Cochrane Handbook for Systematic Reviews of Interventions*. 2nd ed. Chichester (UK): John Wiley & Sons; 2019. doi:10.1002/9781119536604
10. Guyatt GH, Oxman AD, Kunz R, Woodcock J, Brozek J, Helfand M, et al.; GRADE Working Group. GRADE guidelines: 8. Rating the quality of evidence—indirectness. *Journal of Clinical Epidemiology*. 2011;64(12):1303–1310. doi:10.1016/j.jclinepi.2011.04.014. PMID: 21802903.
11. van der Worp HB, Howells DW, Sena ES, Porritt MJ, Rewell S, O'Collins V, Macleod MR. Can animal models of disease reliably inform human studies? *PLoS Medicine*. 2010;7(3):e1000245. doi:10.1371/journal.pmed.1000245. PMID: 20361020.
12. Toulmin SE. *The Uses of Argument*. Cambridge: Cambridge University Press; 1958. (Updated ed. 2003, doi:10.1017/CBO9780511840005).
13. Dung PM. On the acceptability of arguments and its fundamental role in nonmonotonic reasoning, logic programming and $n$-person games. *Artificial Intelligence*. 1995;77(2):321–357. doi:10.1016/0004-3702(94)00041-X
14. Groth P, Gibson A, Velterop J. The anatomy of a nanopublication. *Information Services & Use*. 2010;30(1–2):51–56. doi:10.3233/ISU-2010-0613
15. Clark T, Ciccarese PN, Goble CA. Micropublications: A semantic model for claims, evidence, arguments and annotations in biomedical communications. *Journal of Biomedical Semantics*. 2014;5:28. doi:10.1186/2041-1480-5-28. PMID: 26261718.
16. Moreau L, Missier P, editors; Belhajjame K, B'Far R, Cheney J, Coppens S, et al. *PROV-DM: The PROV Data Model*. World Wide Web Consortium (W3C) Recommendation; 2013 Apr 30. https://www.w3.org/TR/2013/REC-prov-dm-20130430/
17. Wilkinson MD, Dumontier M, Aalbersberg IJ, Appleton G, Axton M, Baak A, et al. The FAIR Guiding Principles for scientific data management and stewardship. *Scientific Data*. 2016;3:160018. doi:10.1038/sdata.2016.18. PMID: 26978244.
18. Kilicoglu H, Shin D, Fiszman M, Rosemblat G, Rindflesch TC. SemMedDB: A PubMed-scale repository of biomedical semantic predications. *Bioinformatics*. 2012;28(23):3158–3160. doi:10.1093/bioinformatics/bts591. PMID: 23044550.
19. Chandak P, Huang K, Zitnik M. Building a knowledge graph to enable precision medicine. *Scientific Data*. 2023;10(1):67. doi:10.1038/s41597-023-01960-3. PMID: 36732524.
20. Wadden D, Lin S, Lo K, Wang LL, van Zuylen M, Cohan A, Hajishirzi H. Fact or fiction: Verifying scientific claims. In: *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)*. 2020. p. 7534–7550. doi:10.18653/v1/2020.emnlp-main.609
21. Lehman E, DeYoung J, Barzilay R, Wallace BC. Inferring which medical treatments work from reports of clinical trials. In: *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (NAACL-HLT)*. 2019. p. 3705–3717. doi:10.18653/v1/N19-1371
22. Marshall IJ, Kuiper J, Wallace BC. RobotReviewer: Evaluation of a system for automatically assessing bias in clinical trials. *Journal of the American Medical Informatics Association*. 2016;23(1):193–201. doi:10.1093/jamia/ocv044. PMID: 26104742.
23. Chen W, Wang H, Chen J, Zhang Y, Wang H, Li S, Zhou X, Wang WY. TabFact: A large-scale dataset for table-based fact verification. In: *International Conference on Learning Representations (ICLR)*. 2020. arXiv:1909.02164. doi:10.48550/arXiv.1909.02164
24. Lu X, Pan L, Liu Q, Nakov P, Kan MY. SCITAB: A challenging benchmark for compositional reasoning and claim verification on scientific tables. In: *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP)*. 2023. p. 7787–7813. doi:10.18653/v1/2023.emnlp-main.483
25. Bryan P, editor; Zyp K; Nottingham M, editor. JavaScript Object Notation (JSON) Pointer. Internet Engineering Task Force (IETF) RFC 6901; 2013 Apr. doi:10.17487/RFC6901
26. Bryan P, Nottingham M, editors. JavaScript Object Notation (JSON) Patch. Internet Engineering Task Force (IETF) RFC 6902; 2013 Apr. doi:10.17487/RFC6902
27. Rundgren A, Jordan B, Erdtman S. JSON Canonicalization Scheme (JCS). RFC 8785 (Independent Submission, Informational). RFC Editor; 2020 Jun. doi:10.17487/RFC8785
28. Davey BA, Priestley HA. *Introduction to Lattices and Order*. 2nd ed. Cambridge: Cambridge University Press; 2002. doi:10.1017/CBO9780511809088
29. Dushnik B, Miller EW. Partially ordered sets. *American Journal of Mathematics*. 1941;63(3):600–610. doi:10.2307/2371374
30. Davis M, Suignard M, editors. *Unicode Security Considerations*. Unicode Technical Report #36 (UTR #36), Revision 15 (Stabilized Technical Report). Unicode Consortium; 2014 Sep 19. https://www.unicode.org/reports/tr36/tr36-15.html
31. Begley CG, Ellis LM. Drug development: Raise standards for preclinical cancer research. *Nature*. 2012;483(7391):531–533. doi:10.1038/483531a. PMID: 22460880.
32. Scannell JW, Blanckley A, Boldon H, Warrington B. Diagnosing the decline in pharmaceutical R&D efficiency. *Nature Reviews Drug Discovery*. 2012;11(3):191–200. doi:10.1038/nrd3681. PMID: 22378269.
33. Richeldi L, du Bois RM, Raghu G, Azuma A, Brown KK, Costabel U, et al.; INPULSIS Trial Investigators. Efficacy and safety of nintedanib in idiopathic pulmonary fibrosis. *New England Journal of Medicine*. 2014;370(22):2071–2082. doi:10.1056/NEJMoa1402584. PMID: 24836310.
34. King TE Jr, Bradford WZ, Castro-Bernardini S, Fagan EA, Glaspole I, Glassberg MK, et al.; ASCEND Study Group. A phase 3 trial of pirfenidone in patients with idiopathic pulmonary fibrosis. *New England Journal of Medicine*. 2014;370(22):2083–2092. doi:10.1056/NEJMoa1402582. PMID: 24836312.
35. Richeldi L, Azuma A, Cottin V, Hesslinger C, Stowasser S, Valenzuela C, et al.; 1305-0013 Trial Investigators. Trial of a preferential phosphodiesterase 4B inhibitor for idiopathic pulmonary fibrosis. *New England Journal of Medicine*. 2022;386(23):2178–2187. doi:10.1056/NEJMoa2201737. PMID: 35569036.
36. Ma HY, Vander Heiden JA, Uttarwar S, Xi Y, N'Diaye EN, LaCanna R, et al. Inhibition of MRTF activation as a clinically achievable anti-fibrotic mechanism for pirfenidone. *European Respiratory Journal*. 2023;61(4):2200604. doi:10.1183/13993003.00604-2022. PMID: 36585256.
37. McMurray JJV, Packer M, Desai AS, Gong J, Lefkowitz MP, Rizkala AR, et al.; PARADIGM-HF Investigators and Committees. Angiotensin–neprilysin inhibition versus enalapril in heart failure. *New England Journal of Medicine*. 2014;371(11):993–1004. doi:10.1056/NEJMoa1409077. PMID: 25176015.
38. Solomon SD, McMurray JJV, Anand IS, Ge J, Lam CSP, Maggioni AP, et al.; PARAGON-HF Investigators and Committees. Angiotensin–neprilysin inhibition in heart failure with preserved ejection fraction. *New England Journal of Medicine*. 2019;381(17):1609–1620. doi:10.1056/NEJMoa1908655. PMID: 31475794.
39. Armstrong PW, Pieske B, Anstrom KJ, Ezekowitz J, Hernandez AF, Butler J, et al.; VICTORIA Study Group. Vericiguat in patients with heart failure and reduced ejection fraction. *New England Journal of Medicine*. 2020;382(20):1883–1893. doi:10.1056/NEJMoa1915928. PMID: 32222134.
40. von Lueder TG, Wang BH, Kompa AR, Huang L, Webb R, Jordaan P, Atar D, Krum H. Angiotensin receptor neprilysin inhibitor LCZ696 attenuates cardiac remodeling and dysfunction after myocardial infarction by reducing cardiac fibrosis and hypertrophy. *Circulation: Heart Failure*. 2015;8(1):71–78. doi:10.1161/CIRCHEARTFAILURE.114.001785. PMID: 25362207.
41. Reck M, Rodríguez-Abreu D, Robinson AG, Hui R, Csőszi T, Fülöp A, et al.; KEYNOTE-024 Investigators. Pembrolizumab versus chemotherapy for PD-L1-positive non-small-cell lung cancer. *New England Journal of Medicine*. 2016;375(19):1823–1833. doi:10.1056/NEJMoa1606774. PMID: 27718847.
42. Mok TS, Wu YL, Ahn MJ, Garassino MC, Kim HR, Ramalingam SS, et al.; AURA3 Investigators. Osimertinib or platinum–pemetrexed in EGFR T790M-positive lung cancer. *New England Journal of Medicine*. 2017;376(7):629–640. doi:10.1056/NEJMoa1612674. PMID: 27959700.
43. Wu YL, Tsuboi M, He J, John T, Grohe C, Majem M, et al.; ADAURA Investigators. Osimertinib in resected EGFR-mutated non-small-cell lung cancer. *New England Journal of Medicine*. 2020;383(18):1711–1723. doi:10.1056/NEJMoa2027071. PMID: 32955177.
44. Lee Y, Kim TM, Kim DW, Kim S, Kim M, Keam B, Ku JL, Heo DS. Preclinical modeling of osimertinib for NSCLC with EGFR exon 20 insertion mutations. *Journal of Thoracic Oncology*. 2019;14(9):1556–1566. doi:10.1016/j.jtho.2019.05.006. PMID: 31108249.
45. Hadley J, Pournader R, editors. *Unicode Security Mechanisms*. Unicode Technical Standard #39 (UTS #39), Version 18.0.0, Revision 34. Unicode Consortium; 2026 Aug 27. https://www.unicode.org/reports/tr39/tr39-34.html
46. Lamarche LB, Koch C, Khalid S, Khan MZ, Zessis R, Clement ME, et al. Complete loss of SLC30A8 in humans improves glucose metabolism and beta cell function. *Diabetologia*. 2025;68(12):2754–2766. doi:10.1007/s00125-025-06530-3. PMID: 41020949.
47. Dwivedi OP, Lehtovirta M, Hastoy B, Chandra V, Krentz NAJ, Kleiner S, et al. Loss of ZnT8 function protects against diabetes by enhanced insulin secretion. *Nature Genetics*. 2019;51(11):1596–1606. doi:10.1038/s41588-019-0513-9. PMID: 31676859.
48. Balke EM, Demeester S, Lee D, Gillard P, Hilbrands R, Van de Velde U, et al. SLC30A8 polymorphism and BMI complement HLA-A\*24 as risk factors for poor graft function in islet allograft recipients. *Diabetologia*. 2018;61(7):1623–1632. doi:10.1007/s00125-018-4609-z. PMID: 29679103.
49. Sintov E, Nikolskiy I, Barrera V, Hyoje-Ryu Kenty J, Atkin AS, Gerace D, et al. Whole-genome CRISPR screening identifies genetic manipulations to reduce immune rejection of stem cell-derived islets. *Stem Cell Reports*. 2022;17(9):1976–1990. doi:10.1016/j.stemcr.2022.08.002. PMID: 36055241.
50. Szymczak F, Alvelos MI, Marín-Cañas S, Castela Â, Demine S, Colli ML, et al. Transcription and splicing regulation by NLRC5 shape the interferon response in human pancreatic β cells. *Science Advances*. 2022;8(37):eabn5732. doi:10.1126/sciadv.abn5732. PMID: 36103539.
51. van der Torren CR, Zaldumbide A, Duinkerken G, Brand-Schaaf SH, Peakman M, Stangé G, et al. Immunogenicity of human embryonic stem cell-derived beta cells. *Diabetologia*. 2017;60(1):126–133. doi:10.1007/s00125-016-4125-y. PMID: 27787618.
52. Golec E, Ekström A, Noga M, Omar-Hmeadi M, Lund PE, Villoutreix BO, et al. Alternative splicing encodes functional intracellular CD59 isoforms that mediate insulin secretion and are down-regulated in diabetic islets. *Proceedings of the National Academy of Sciences of the United States of America*. 2022;119(24):e2120083119. doi:10.1073/pnas.2120083119. PMID: 35666870.
53. Bradley K, Moore C, Ishahak M, Maestas MM, Veronese-Paniagua DA, Millman JR. Divergent cell-type specific hypoxia responses in human stem cell-derived and primary islets. *Scientific Reports*. 2026;16(1):21788. doi:10.1038/s41598-026-52074-w. PMID: 42120510.
54. Corte T, Bonella F, Crestani B, Demedts MG, Richeldi L, Coeck C, et al. Safety, tolerability and appropriate use of nintedanib in idiopathic pulmonary fibrosis. *Respiratory Research*. 2015;16:116. doi:10.1186/s12931-015-0276-5. PMID: 26400368.
