"""Exercise trajectory and arm-role verification independently of the typed layer."""
from dataclasses import replace
import unittest

import ceg_reference as c


class ArmBindingTests(unittest.TestCase):
    def setUp(self):
        self.atom = c.EvidenceAtom(
            atom_id="ATOM:S1:O1", outcome_tuple="S1:O1", study_id="S1",
            endpoint="biomarker level", context=c.ContextSignature({"model": "clinical"}),
            contrast=c.MultiArmContrast(("A1",), ("A0",), "pairwise"),
            focal_quantity=c.QuantitySpec("point_level", "=", "12.4", unit="ng/mL", unit_dimension="mass_concentration"),
            comparator_quantity=c.QuantitySpec("point_level", "=", "24.8", unit="ng/mL", unit_dimension="mass_concentration"),
            statistic_kind="mean", sample_size=20, p_value_or_interval=None,
            polarity="favorable", provenance=c.ProvenancePin("D1", "Table 1", "12.4 vs 24.8 ng/mL", False, True),
        )
        self.aliases = {"A1": ("Drug X",), "A0": ("placebo",), "A2": ("high dose",)}

    def errors(self, sentence):
        return c.verify_prose_sentence("In S1:O1 " + sentence, {"S1:O1": self.atom}, self.aliases)

    def test_valid_trajectories(self):
        for sentence in (
            "biomarker level fell from 24.8 ng/mL in placebo to 12.4 ng/mL in Drug X.",
            "biomarker level moved to 12.4 ng/mL on Drug X from 24.8 ng/mL on placebo.",
            "biomarker level fell from 24.8 ng/mL to 12.4 ng/mL.",
            "Drug X reduced biomarker level from 24.8 ng/mL in placebo to 12.4 ng/mL.",
            "compared with placebo, Drug X reduced biomarker level to 12.4 ng/mL from 24.8 ng/mL.",
            "biomarker level moved from 24.8 ng/mL (placebo) to 12.4 ng/mL (Drug X).",
            "biomarker level was 12.4 ng/mL on Drug X versus 24.8 ng/mL on placebo.",
        ):
            with self.subTest(sentence=sentence):
                self.assertEqual(self.errors(sentence), [])

    def test_unreliable_trajectories(self):
        for code, sentence in (
            ("ARM_VALUE_SWAP", "biomarker level fell from 24.8 ng/mL in Drug X to 12.4 ng/mL in placebo."),
            ("ARM_VALUE_SWAP", "biomarker level moved from 24.8 ng/mL (Drug X) to 12.4 ng/mL (placebo)."),
            ("ARM_VALUE_SWAP", "biomarker level moved to 12.4 ng/mL in placebo from 24.8 ng/mL in Drug X."),
            ("ARM_VALUE_SWAP", "placebo reduced biomarker level from 24.8 ng/mL to 12.4 ng/mL."),
            ("FROM_TO_SWAP", "biomarker level moved from 12.4 ng/mL to 24.8 ng/mL."),
            ("NON_CONTRAST_MULTI_ARM", "Drug X and placebo moved from 24.8 ng/mL to 12.4 ng/mL."),
            ("DIRECTION_REVERSAL", "biomarker level rose from 24.8 ng/mL in placebo to 12.4 ng/mL in Drug X."),
        ):
            with self.subTest(sentence=sentence):
                self.assertTrue(any(e.startswith("I3_CLAUSE_" + code) for e in self.errors(sentence)))

    def test_rename_preserves_ambiguity(self):
        text = "In S1:O1 biomarker level was 12.4 ng/mL on Drug X versus 24.8 ng/mL on placebo and high dose."
        for prefix in ("", "VAR:S1:"):
            atom = replace(self.atom, contrast=c.MultiArmContrast((prefix + "A1",), (prefix + "A0",), "pairwise"))
            aliases = {prefix + k: v for k, v in self.aliases.items()}
            errors = c.verify_prose_sentence(text, {"S1:O1": atom}, aliases)
            self.assertTrue(any("I3_CLAUSE_MULTI_ARM_AMBIGUITY" in e for e in errors))

    def test_registry_scopes_labels(self):
        text = "In S1:O1 biomarker level was 12.4 ng/mL on Drug X versus 24.8 ng/mL on placebo."
        aliases = {**self.aliases, "other": ("placebo",)}
        arms = {"S1": set(self.aliases), "S2": {"other"}}
        self.assertEqual(c._check_arm_order(text, self.atom, aliases, frozenset(), study_variables=arms), [])
        bad = text[:-1] + " and high dose."
        errors = c._check_arm_order(bad, self.atom, aliases, frozenset(), study_variables=arms)
        self.assertTrue(any("I3_CLAUSE_MULTI_ARM_AMBIGUITY" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
