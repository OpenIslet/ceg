"""Publication checks, using only the Python standard library and this package."""
import json
import re
import unittest
from pathlib import Path

from publication import build
from publication import measure_record_size as size


PAPER = Path(__file__).resolve().parents[1]
LEDGER = json.loads((PAPER / "audit/BIBLIOGRAPHY-PRIMARY-LEDGER.json").read_text(encoding="utf-8"))


class PublicationTests(unittest.TestCase):
    def test_author_metadata(self):
        examples = (
            ("**Author:** Dr A. Reviewer (ORCID: https://orcid.org/0000-0000-0000-0000)", "Dr A. Reviewer"),
            ("**Author:** `agent-kev` (https://github.com/agent-kev)  ", "agent-kev"),
            ("**Author:** Jane Q. Researcher (https://orcid.org/0000-0000-0000-0000)", "Jane Q. Researcher"),
            ("**Author:** `Jean-Marie D’Arcy`", "Jean-Marie D’Arcy"),
            ("**Author:**\n**Contact:** example", ""),
            ("---\n**Author:** Elsewhere", ""),
        )
        for source, expected in examples:
            with self.subTest(source=source):
                self.assertEqual(build.manuscript_author("# Title\n\n" + source + "\n"), expected)

    def test_citation_counts(self):
        added = sum(value for key, value in LEDGER.items() if key.endswith("_new_references_added"))
        self.assertEqual(LEDGER["v3_6_new_references_added"], 1)
        self.assertEqual(LEDGER["v2_references_audited"] + added, LEDGER["total_references"])
        self.assertEqual(len(LEDGER["references"]), LEDGER["total_references"])
        self.assertTrue((PAPER / LEDGER["manuscript"]).is_file())
        self.assertEqual(build.SOURCE.read_bytes(), (PAPER / "manuscript.md").read_bytes())

    def test_doi_targets_and_labels(self):
        # The generated source already exists in this proof. No PDF tooling is
        # needed to compare its complete DOI inventory against the references.
        dois = [item["doi"] for item in LEDGER["references"] if item.get("doi")]
        self.assertEqual(len(set(dois)), 51)
        typ = (build.HERE / (build.STEM + ".typ")).read_text(encoding="utf-8")
        self.assertNotRegex(typ, r'(?i)#link\("doi:')
        entries = re.findall(r'#link\("https://doi.org/([^"]+)", "doi:([^"]+)"\)', typ)
        self.assertCountEqual(entries, [(doi, doi) for doi in dois])
        self.assertEqual(build.resolve_doi_links(typ), typ)
        self.assertEqual(build.resolve_doi_links('#link("doi:10.1234/a_b(c)")[alternate]'),
                         '#link("https://doi.org/10.1234/a_b(c)")[alternate]')

    def test_current_size_check(self):
        text = build.SOURCE.read_text(encoding="utf-8")
        m = size.measure()
        self.assertEqual(json.loads(size.RESULT_FILE.read_text(encoding="utf-8")), m)
        self.assertTrue(size.claims_match(text, m))
        claims = " ".join(size.manuscript_claims(m))
        for wrong in ("### 6.8 Evaluation\n" + claims, "### 7.3 Test\n" + claims * 2,
                      "### 7.3 Test\n" + claims.replace("34 atoms", "35 atoms")):
            self.assertFalse(size.claims_match(wrong, m))
        for key in ("total_bytes", "median_bytes_per_atom", "max_bytes_per_atom", "studies"):
            with self.subTest(changed=key):
                self.assertFalse(size.claims_match(text, {**m, key: m[key] + 1}))
