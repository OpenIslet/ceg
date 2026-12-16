"""CEG 3.4 unit, endpoint and role regressions on the minimal package."""
import json
import unittest
from dataclasses import replace
from pathlib import Path

import ceg_reference as ceg


class UnitChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        package = Path(ceg.__file__).resolve().parent / "examples" / "minimal_valid_package.json"
        cls.graph = ceg.load_ceg_package_from_json(json.loads(package.read_text()))["graph"]
        cls.atom = cls.graph.atoms["S1:O1"]

    def errors(self, text, atom=None):
        return ceg.verify_prose_sentence(
            "In S1:O1 " + text, {"S1:O1": atom or self.atom}, self.graph.arm_aliases,
        )

    def test_si_symbols_and_words(self):
        for x, y in (("mg/L", "Mg/L"), ("ng/mL", "ng/ML"), ("mL/year", "ML/year"), ("mm", "mM")):
            with self.subTest(x=x, y=y):
                self.assertNotEqual(ceg.canonical_unit(x), ceg.canonical_unit(y))
                self.assertNotEqual(ceg.normalize_endpoint_name("Value at 5 " + x),
                                    ceg.normalize_endpoint_name("value at 5 " + y))
        for x, y in (("mg/l", "mg/L"), ("ng/ml", "ng/mL"), ("µM", "uM"), ("Months", "months")):
            self.assertEqual(ceg.canonical_unit(x), ceg.canonical_unit(y))

    def test_endpoint_mask_keeps_si_case(self):
        a = replace(self.atom, endpoint="Response at 5 mM")
        self.assertEqual(self.errors("response at 5 mM was 12.4 ng/mL.", a), [])
        self.assertTrue(self.errors("response at 5 mm was 12.4 ng/mL.", a))

    def test_header_scope(self):
        for header in ("(mg/mL)", "(ng/ML)", "(mg/mL) (ng/mL)", "(Wh/kg)", "(kg/ha)", "(xyz/ha)"):
            text = "Serum biomarker concentration " + header + " was 12.4 with Drug X versus 24.8 with placebo"
            for suffix in (".", " at follow-up (h).", " at follow-up (mg/mL)."):
                with self.subTest(text=text, suffix=suffix):
                    self.assertTrue(self.errors(text + suffix))
        for header in ("(ng/mL)", "(ng/mL) (ng/ml)"):
            text = "Serum biomarker concentration " + header + " was 12.4 with Drug X versus 24.8 with placebo"
            self.assertEqual(self.errors(text + " at follow-up (h)."), [])
        self.assertTrue(self.errors("Concentration was 12.4 (mg/mL) with Drug X."))
        self.assertEqual(self.errors("Concentration was 12.4 (ng/mL) with Drug X."), [])

    def test_dimensions_and_magnitude(self):
        for symbol, dimension in (("mM", "length"), ("mm", "molarity"), ("Mg/L", "mass_concentration")):
            with self.assertRaises(ValueError):
                ceg.QuantitySpec("point_level", "=", "5", unit=symbol, unit_dimension=dimension).validate()
        self.assertTrue(self.errors("Concentration was 12.4 mg/mL."))
        self.assertTrue(self.errors("Concentration was 0.0000124 mg/mL."))
        self.assertEqual(self.errors("Concentration was 12.4 ng/mL."), [])

    def test_rate_and_sample(self):
        self.assertEqual(ceg.extract_mentions("requests per second"), [])
        self.assertEqual(ceg.extract_prose_numeric_mentions("1 second"), [("1", "s")])
        self.assertTrue(self.errors("Serum biomarker concentration (n = 24.8 ng/mL)."))
        self.assertEqual(self.errors("Serum biomarker concentration (n = 120)."), [])

    def test_ratio_fields(self):
        for quantity in (
            ceg.QuantitySpec("point_level", "=", "0.62", unit="ng/mL", unit_dimension="mass_concentration"),
            ceg.QuantitySpec("relative_change", "=", "0.62", unit="ratio", change_direction="increase"),
        ):
            a = replace(self.atom, statistic_kind="hazard_ratio", focal_quantity=quantity, comparator_quantity=None)
            with self.assertRaisesRegex(ValueError, "RATIO_STATISTIC"):
                a.validate(self.graph.study_variables[a.study_id], self.graph.raw_mentioned_arms_by_tuple[a.outcome_tuple])
            prop = ceg.proposition_from_atom(a, "P")
            self.assertTrue(ceg.verify_typed_proposition_homomorphism(prop, {a.outcome_tuple: a}))


if __name__ == "__main__":
    unittest.main()
