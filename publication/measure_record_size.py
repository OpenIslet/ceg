#!/usr/bin/env python3
"""Measure the serialized size of the EvidenceAtoms of the 12-study real-text corpus.

Run from this folder:

    PYTHONDONTWRITEBYTECODE=1 python3 -B measure_record_size.py
    PYTHONDONTWRITEBYTECODE=1 python3 -B measure_record_size.py --check ../CEG-JOURNAL-MANUSCRIPT-V3.9.md

The first form writes record_size_v3.9.json. The second form recomputes the figures and
verifies that the record-size sentences of section 7.3 of the manuscript state them.

The script imports the package code read-only and writes nothing outside this folder.
Standard library only. Sizes are bytes of RFC 8785 canonical JSON, as produced by
ceg_reference.canonical_json_bytes; no tokenizer is involved.
"""
import sys

sys.dont_write_bytecode = True

import json
import re
import statistics
from collections.abc import Mapping
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
sys.path.insert(0, str(PKG))

import ceg_reference as ref  # noqa: E402
import ceg_real_text_evaluation as real_text  # noqa: E402

RESULT_FILE = HERE / f"record_size_v{ref.REFERENCE_VERSION}.json"


def measure() -> dict:
    graph = real_text.build_real_text_corpus()[0]
    atoms = graph.atoms
    atoms = list(atoms.values()) if isinstance(atoms, Mapping) else list(atoms)
    atoms.sort(key=lambda a: a.atom_id)
    sizes = [len(ref.canonical_json_bytes(ref._atom_to_dict(a))) for a in atoms]
    studies = sorted({a.study_id for a in atoms})
    per_study = [sum(1 for a in atoms if a.study_id == s) for s in studies]
    total = sum(sizes)
    med = statistics.median(sizes)
    if isinstance(med, float) and med.is_integer():
        med = int(med)
    return {
        "source": "ceg_real_text_evaluation.build_real_text_corpus",
        "serialization": "RFC 8785 canonical JSON of each atom (ceg_reference.canonical_json_bytes)",
        "unit": "bytes",
        "studies": len(studies),
        "atoms": len(atoms),
        "atoms_per_study_min": min(per_study),
        "atoms_per_study_max": max(per_study),
        "total_bytes": total,
        "median_bytes_per_atom": med,
        "min_bytes_per_atom": min(sizes),
        "max_bytes_per_atom": max(sizes),
        "mean_bytes_per_study": round(total / len(studies), 1),
        "bytes_per_atom": {a.atom_id: n for a, n in zip(atoms, sizes)},
    }


NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def manuscript_claims(m: dict) -> list:
    per_study_kb = m["total_bytes"] / m["studies"] / 1000
    return [
        f"In v{ref.REFERENCE_VERSION} the {m['atoms']} revised atoms occupied {m['total_bytes']:,} bytes in total, "
        f"with a median of {m['median_bytes_per_atom']:,} bytes and a range of "
        f"{m['min_bytes_per_atom']:,} to {m['max_bytes_per_atom']:,}.",
        f"The {m['studies']} sampled studies contributed {NUMBER_WORDS[m['atoms_per_study_min']]} "
        f"to {NUMBER_WORDS[m['atoms_per_study_max']]} atoms each, averaging {per_study_kb:.1f} kB per study.",
    ]


def claims_match(text: str, m: dict) -> bool:
    """Require both measurements together in §7.3, excluding historical claims."""
    sections = re.findall(r"^### 7\.3[ \t].*?(?=^#{1,3}[ \t]|\Z)", text, re.M | re.S)
    if len(sections) != 1:
        return False
    block = " ".join(sections[0].split())
    expected = " ".join(manuscript_claims(m))
    starts = re.findall(rf"In v{re.escape(ref.REFERENCE_VERSION)} the [\d,]+ revised atoms occupied ", block)
    return block.count(expected) == 1 and len(starts) == 1


def main() -> int:
    m = measure()
    if len(sys.argv) == 3 and sys.argv[1] == "--check":
        text = Path(sys.argv[2]).read_text(encoding="utf-8")
        if json.loads(RESULT_FILE.read_text(encoding="utf-8")) != m:
            print("RECORD SIZE MISMATCH: stored measurement differs from revised corpus")
            return 1
        if not claims_match(text, m):
            print("RECORD SIZE MISMATCH: expected exactly once in §7.3:", *manuscript_claims(m))
            return 1
        print(f"RECORD SIZE OK: {len(manuscript_claims(m))} statements in {Path(sys.argv[2]).name} match the measured sizes")
        return 0
    if len(sys.argv) != 1:
        print(__doc__)
        return 2
    out = RESULT_FILE
    out.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out.name}: {m['atoms']} atoms, {m['studies']} studies, {m['total_bytes']:,} bytes, "
          f"median {m['median_bytes_per_atom']:,} bytes per atom")
    return 0


if __name__ == "__main__":
    sys.exit(main())
