"""Compare the current article's result tables with the measured inputs."""
import json
import re
import unittest
from pathlib import Path

from publication import build

ROOT = Path(__file__).resolve().parents[1]
REGIMES = [
    "V0_citation_presence", "V1_study_pool_numeric", "V2_prose_pooled_permitted",
    "V2s_prose_pooled_rejected", "V3_full_ceg",
]
STRATEGIES = ["Citation resolution", "Study-wide numeral matching", "Permissive prose checks",
              "Strict prose checks", "Full verification"]


def data(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def rows(article, number):
    caption = rf"^\*\*Table {re.escape(number)}\. [^\n]+\*\*\n\n((?:\|[^\n]*\|\n)+)"
    matches = re.findall(caption, article, re.M)
    if len(matches) != 1:
        raise ValueError(f"Missing or repeated Table {number}")
    return [[cell.strip() for cell in line[1:-1].split("|")] for line in matches[0].splitlines()]


class ReviewResults(unittest.TestCase):
    def test_bibliography(self):
        ledger = data("audit/BIBLIOGRAPHY-PRIMARY-LEDGER.json")
        refs = ledger["references"]
        self.assertEqual([int(x["ref_num"]) for x in refs], list(range(1, 55)))
        self.assertEqual(refs[-1]["pmid"], "26400368")
        text = build.SOURCE.read_text(encoding="utf-8")
        body, listing = text.split("## References\n")
        self.assertIn("[54, Table 3]", body)
        entries = re.findall(r"^(\d+)\. ([^\n]+)", listing, re.M)
        self.assertEqual([int(n) for n, _ in entries], list(range(1, 55)))
        for (_, entry), item in zip(entries, refs, strict=True):
            if item.get("pmid"):
                self.assertIn(f"PMID: {item['pmid']}.", entry)
            if item.get("doi"):
                self.assertIn("doi:" + item["doi"], entry)

    def test_revised_results(self):
        article = build.SOURCE.read_text(encoding="utf-8")
        self.assertEqual(build.SOURCE.read_bytes(), (ROOT / "manuscript.md").read_bytes())
        pdf = (ROOT / (build.STEM + ".pdf")).read_bytes()
        self.assertEqual(pdf, (ROOT / "context-evidence-graph.pdf").read_bytes())
        self.assertEqual(pdf, (build.HERE / (build.STEM + ".pdf")).read_bytes())
        syn, real = data("benchmark_results_v3.9.json"), data("real_text_results_v3.9.json")
        self.assertEqual((syn["reference_version"], real["reference_version"]), ("3.9", "3.9"))
        self.assertEqual(syn["total_cases"], syn["adversarial_cases"] + syn["valid_cases"])
        totals = []
        for title, regime in zip(STRATEGIES, REGIMES, strict=True):
            parts = [v[regime] for v in syn["overall_summary"].values()]
            def total(k):
                return sum(x[k] for x in parts)
            self.assertEqual(total("adversarial_total"), syn["adversarial_cases"])
            self.assertEqual(total("valid_total"), syn["valid_cases"])
            values = [total("adversarial_rejected"), total("valid_accepted"), total("valid_rejected")]
            totals.append([title, *(f"{n:,}" for n in values)])
        table = rows(article, "2")
        self.assertEqual(table[2:], totals)
        self.assertEqual([int(re.search(r"\(([\d,]+)\)", s)[1].replace(",", "")) for s in table[0][1:]],
                         [syn["adversarial_cases"], syn["valid_cases"], syn["valid_cases"]])
        figure = (build.HERE / "figures/fig3.typ").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r'\("[^"]+",(\d+),(\d+)\)', figure),
                         [(x[1].replace(",", ""), x[2].replace(",", "")) for x in totals])

        families = {k.split("_", 1)[0]: v for k, v in syn["per_stratum_breakdown"].items()}
        codes = [k.split("_", 1)[0] for k in REGIMES]
        distribution = {
            "3": ("F", range(1, 11)), "3b": ("P", range(1, 5)),
            "4": ("F", range(11, 21)), "4b": ("P", range(5, 9)),
            "5": ("R", range(1, 5)), "6": ("T", (5, 11, 14, 15, 16, 17, 18)),
            "7": ("G", (1, 2, 3, 4, 5, 0)),
        }
        checked = []
        for number, (prefix, indices) in distribution.items():
            table = rows(article, number)
            self.assertEqual(table[0][1:], ["Cases", *codes])
            expected_ids = [prefix + str(k) for k in indices]
            self.assertEqual([r[0].split()[0] for r in table[2:]], expected_ids)
            for row, key in zip(table[2:], expected_ids, strict=True):
                case = families[key]
                decision = "rejected" if case["is_adversarial"] else "accepted"
                values = [case["by_verifier"][r][decision] for r in REGIMES]
                self.assertEqual(row[1:], [str(n) for n in [case["total_cases"], *values]], key)
                checked.append(key)
        self.assertCountEqual(checked, families.keys())
        residual = syn["overall_summary"]["residual"]["V3_full_ceg"]
        self.assertEqual(sum(int(row[1]) for row in rows(article, "5")[2:]), residual["adversarial_total"])
        self.assertEqual(sum(int(row[-1]) for row in rows(article, "5")[2:]), residual["adversarial_rejected"])

        tests = syn["self_tests"]
        expected = []
        for study in ("drug_development", "sport_science"):
            checks = tests["transfer_classifier_vs_definition"][study]
            n = checks["ordered_pairs"]
            expected.append((n - checks["disagreements_with_definition"], n))
        for name, passed, tried in [
            ("scalar_ranking_search", "faithful_rank_assignments", "rank_assignments_tried"),
            ("typed_single_coordinate_mutations", "true_propositions_accepted", "atoms"),
            ("typed_single_coordinate_mutations", "mutants_rejected", "single_coordinate_mutants"),
            ("dual_mode_and_non_prose_surface_lock", "mode_b_self_attesting_rejected", "record_adversarial_cases_tested"),
            ("tamper_and_reattest", "refused_on_expected_code_family", "tampered_records_tried"),
        ]:
            expected.append((tests[name][passed], tests[name][tried]))
        self.assertEqual([tuple(map(int, re.findall(r"\d+", r[1].replace(",", "")))) for r in rows(article, "8")[2:]],
                         expected)

        a, b = real["track_a_verbatim_prose"], real["track_b_grounded_synthesis"]
        domain = rows(article, "9a")
        self.assertEqual(domain[0][1:], codes)
        labels = {"IPF": "Pulmonary fibrosis", "HF": "Heart failure", "ONC": "Oncology"}
        self.assertEqual(domain[2:], [[label, *(str(a["source_anchored_by_domain"][k][v + "_accepted"])
                                                       for v in codes)] for k, label in labels.items()])
        results = rows(article, "9b")
        self.assertEqual([int(re.search(r"\((\d+)\)", cell)[1]) for cell in results[0][1:]],
                         [a["total_verbatim_sentences"], b["valid_cases"], b["adversarial_cases"]])
        self.assertEqual(b["total_cases"], b["valid_cases"] + b["adversarial_cases"])
        self.assertEqual(results[2:], [
            [label, str(a["source_anchored_summary"][r]["accepted"]),
             str(b["overall_summary"][r]["valid_accepted"]), str(b["overall_summary"][r]["adversarial_rejected"])]
            for label, r in zip(STRATEGIES, REGIMES, strict=True)
        ])
        corpus = data("corpus.json")
        counts = corpus["counts"]
        sections = ("core", "descriptive_collection", "counts")
        self.assertEqual(rows(article, "10")[0], ["Item", "Core", "Descriptive collection", "Total"])
        self.assertEqual(rows(article, "10")[2:], [
            [name, *(f"{corpus[section][key]:,}" for section in sections)]
            for name, key in (("Documents", "studies"), ("Study arms or report contexts", "arms"),
                              ("Outcome records", "outcomes"), ("Links", "edges"))
        ])
        for key, n in counts.items():
            self.assertEqual(corpus["core"][key] + corpus["descriptive_collection"][key], n)
        self.assertEqual(corpus["classes"]["literature_report"], corpus["descriptive_collection"]["studies"])
        self.assertEqual(sum(corpus["endpoint_status"].values()), corpus["descriptive_collection"]["outcomes"])
        section = article.split("### 6.9 ")[1].split("## 7. Discussion")[0]
        self.assertIn(f'{corpus["bibliography"]:,} records in the searchable bibliography', section)
        self.assertIn(f'{corpus["reports_with_descriptions"]:,} reports contributed '
                      f'{corpus["endpoint_status"]["descriptive"]:,} descriptions', section)
        self.assertIn(f'{corpus["endpoint_status"]["restricted"]} outcome records retained', section)
        self.assertIn(f'{corpus["classes"]["empirical_primary_study"]:,} primary empirical reports', section)
        self.assertIn(f'{corpus["sources"]["results_text"]:,} outcome records cited results text', section)
        self.assertIn(f'{corpus["sources"]["abstract"]:,} cited an abstract', section)
        self.assertEqual(corpus["outcomes_per_record"], [1, 2, 4, 6, 36])
        self.assertIn("four (interquartile range 2–6, range 1–36)", section)
        self.assertIn(f'{counts["outcomes"]:,} outcome records to {counts["studies"]:,} documents', article)
        self.assertIn("data/extracted/context_evidence_graph.json", article)
        self.assertNotIn("context_evidence_graph_v1.json", article)
        self.assertNotRegex(article.split("## References")[0], r"(?i)scope of this revision|author placeholder|\bv[34]\.\d+")
        self.assertEqual(sum(corpus["classes"].values()), counts["studies"])
        self.assertEqual(sum(corpus["sources"].values()), counts["outcomes"])
        self.assertEqual(sum(corpus["statistics"].values()), counts["outcomes"])
