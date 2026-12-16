"""Regression controls for gated scoping and the four separate structural conventions."""
import json
import unittest
from dataclasses import replace
from pathlib import Path

import ceg_reference as ceg
from ceg_real_text_evaluation import build_real_text_corpus
from ceg_synthetic_benchmark import _build_parametric_base_graph
from domain_vignettes import build_t1d_vignette


def package():
    path = Path(__file__).resolve().parents[1] / "examples" / "minimal_valid_package.json"
    return json.loads(path.read_text(encoding="utf-8"))


class ConventionTests(unittest.TestCase):
    def setUp(self):
        self.graph = _build_parametric_base_graph(0)[0]
        self.scope = ceg.SynthesisClaimRecord(
            record_id="REC-ADV17",
            polarity="SCOPING_QUALIFICATION",
            target_context=self.graph.studies["C100"],
            supporting_tuples=("L100:O1",),
            counterevidence_tuples=(),
            prose_sentences=("In L100:O1 COL1A1 mRNA relative reduction was 65.0%.",),
            typed_propositions=(),
            prospective_gate=ceg.ProspectiveFalsifierGate(
                gate_id="GATE-ADV17",
                unresolved_context_axes=("model_system", "disease_chronicity", "dosing_exposure", "readout_maturity"),
                head_to_head_arms=("drug_arm", "vehicle_arm"),
                primary_readout_and_unit="FVC change (mL)",
                quantitative_pass_threshold=">= 50 mL improvement",
            ),
            requests_direct_quantitative_promotion=False,
        )

    def test_gate_never_upgrades_inadmissible_scoping_support(self):
        for gate in (self.scope.prospective_gate, None):
            for support in (("L100:O1",), ("L100:O1", "C100:O1")):
                rec = replace(self.scope, prospective_gate=gate, supporting_tuples=support)
                result = self.graph.verify_synthesis_record(rec)
                self.assertTrue(result.passed_all_invariants, result.violations)
                self.assertEqual(result.transfer_classes["L100:O1"], "INADMISSIBLE_TRANSFER")
                self.assertEqual(result.promotion_decision, "QUALITATIVE_SCOPING_ONLY")
        incomplete = replace(self.scope.prospective_gate, unresolved_context_axes=("model_system",))
        for rec in (replace(self.scope, prospective_gate=incomplete),
                    replace(self.scope, polarity="SUPPORTS"),
                    replace(self.scope, polarity="CANDIDATE_UPGRADE")):
            result = self.graph.verify_synthesis_record(rec)
            self.assertEqual(result.promotion_decision, "REJECT_INADMISSIBLE_OR_INVALID")

    def test_empty_domain(self):
        axis = ceg.ContextAxisPoset("empty", {})
        with self.assertRaisesRegex(ValueError, "I4_EMPTY_AXIS_DOMAIN"):
            axis.validate()
        with self.assertRaisesRegex(ValueError, "I4_EMPTY_AXIS_DOMAIN"):
            ceg.ContextLatticeSpec({"empty": axis}, {}).validate()
        ceg.ContextAxisPoset("x", {"one": frozenset({"one"})}).validate()

    def test_duplicate_proposition_identifiers_within_record(self):
        raw = package()
        # Exercise author-time checks on a new manifest-free record.
        raw["claims"][0].pop("attestation_sha256")
        props = raw["claims"][0]["typed_propositions"]
        props.append(dict(props[0]))
        for locked in (False, True):
            raw["check_top_digests"] = locked
            decision = ceg.verify_ceg_package_json(raw)
            self.assertFalse(decision["passed"])
            self.assertIn("I1_DUPLICATE_PROPOSITION_ID", str(decision["violations"]))
        props[1]["proposition_id"] = "P2"
        self.assertTrue(ceg.verify_ceg_package_json(raw)["passed"])

    def test_single_arm_comparator_slot(self):
        tup = "P100:O1"
        old = self.graph.atoms[tup]
        contrast = ceg.MultiArmContrast(("VAR:P100:Drug",), (), "single_arm")
        atom = replace(old, contrast=contrast)
        args = self.graph.study_variables["P100"], contrast.focal_arms
        with self.assertRaisesRegex(ValueError, "SINGLE_ARM_WITH_COMPARATOR_QUANTITY"):
            atom.validate(*args)
        replace(atom, comparator_quantity=None).validate(*args)
        graph = replace(self.graph, atoms={**self.graph.atoms, tup: atom},
                        raw_mentioned_arms_by_tuple={**self.graph.raw_mentioned_arms_by_tuple, tup: args[1]})
        rec = replace(self.scope, supporting_tuples=(tup,), prose_sentences=(), prospective_gate=None)
        self.assertIn("SINGLE_ARM_WITH_COMPARATOR_QUANTITY", str(graph.verify_graph_integrity()))
        result = graph.verify_synthesis_record(rec)
        self.assertFalse(result.passed_all_invariants)
        self.assertIn("SINGLE_ARM_WITH_COMPARATOR_QUANTITY", str(result.violations))

    def test_silent_context_substitution(self):
        tup = "L100:O1"
        bad = replace(self.graph.atoms[tup], context=self.graph.studies["C100"])
        graph = replace(self.graph, atoms={**self.graph.atoms, tup: bad})
        self.assertIn("OUTCOME_CONTEXT_MISMATCH", str(graph.verify_graph_integrity()))
        result = graph.verify_synthesis_record(self.scope)
        self.assertFalse(result.passed_all_invariants)
        self.assertIn("OUTCOME_CONTEXT_MISMATCH", str(result.violations))

    def test_explicit_mixed_studies_and_stale_declarations(self):
        t1d = build_t1d_vignette()
        for graph, count in ((build_real_text_corpus()[0], 13), (t1d.graph, 1)):
            self.assertEqual(len(graph.outcome_contexts), count)
            self.assertEqual(graph.verify_graph_integrity(), [])
            for tup in graph.outcome_contexts:
                declarations = dict(graph.outcome_contexts)
                del declarations[tup]
                bad = replace(graph, outcome_contexts=declarations)
                self.assertNotEqual(ceg.compute_graph_digest(graph), ceg.compute_graph_digest(bad))
                self.assertIn("OUTCOME_CONTEXT_MISMATCH", str(bad.verify_graph_integrity()))
                declarations[tup] = graph.studies[graph.atoms[tup].study_id]
                self.assertIn("OUTCOME_CONTEXT_MISMATCH", str(bad.verify_graph_integrity()))
        h1 = next(r for r in t1d.valid_records if r.record_id.startswith("T1D-CEG-H1-"))
        result = t1d.graph.verify_synthesis_record(h1)
        self.assertEqual(set(result.transfer_classes.values()), {"INADMISSIBLE_TRANSFER", "BOUNDED_BRIDGE"})
        self.assertEqual(result.promotion_decision, "QUALITATIVE_SCOPING_ONLY")

    def test_cli_outcome_contexts_flat_and_nested(self):
        raw = package()
        raw["studies"]["S1"]["context"] = {"system": "human_primary_dish"}
        result = ceg.verify_ceg_package_json(raw)
        self.assertFalse(result["passed"])
        self.assertIn("OUTCOME_CONTEXT_MISMATCH", str(result["violations"]))
        raw["outcome_contexts"] = {"S1:O1": {"system": "human_clinical"}}
        self.assertTrue(ceg.verify_ceg_package_json(raw)["passed"])
        nested = {"graph": {k: raw[k] for k in ("studies", "atoms", "lattice", "outcome_contexts")},
                  "claims": raw["claims"]}
        self.assertTrue(ceg.verify_ceg_package_json(nested)["passed"])
        with self.assertRaises(ceg.CEGPackageSchemaError):
            ceg.load_ceg_package_from_json(dict(nested, outcome_contexts={}))
        raw["outcome_contexts"]["S1:O2"] = {"system": "human_clinical"}
        self.assertIn("I1_DANGLING_OUTCOME_CONTEXT", str(ceg.verify_ceg_package_json(raw)["violations"]))
        with self.assertRaises(ceg.CEGPackageSchemaError):
            ceg.load_ceg_package_from_json(dict(raw, outcome_contexts=None))
