# Building the v3.9 manuscript

[Read the article](CEG-JOURNAL-MANUSCRIPT-V3.9.pdf) or [return to the project](../README.md).

The [build script](build.py) converts the [Markdown manuscript](../CEG-JOURNAL-MANUSCRIPT-V3.9.md) to [Typst](CEG-JOURNAL-MANUSCRIPT-V3.9.typ) with Pandoc. The [template](template.typ) uses fonts bundled with Typst. The script embeds the three preserved vector figures from [figures](figures/) and produces matching PDFs here and in the project root. Figure 3 plots the historical v3.3 benchmark. The current evaluation appears in §6.8.

Run this from the project root in a disposable copy with Python 3.12.12, Pandoc 3.10 and Typst 0.15.1 on PATH.

```sh
export PYTHONDONTWRITEBYTECODE=1
python3 -B publication/build.py
(cd publication && shasum -a 256 -c SHA256SUMS)
```

The build replaces the generated Typst and both PDF copies. Compiler versions and platform differences can affect these files. A checksum mismatch requires inspection. The [size measurement](measure_record_size.py) and its [output](record_size_v3.9.json) refer to the canonical JSON for the 34 records in §7.3.

## Repository aliases and historical files

The stable [paper link](../context-evidence-graph.pdf) matches the two versioned v3.9 copies. The unversioned [size result](record_size.json) matches [the current result](record_size_v3.9.json). CI checks these aliases. After rebuilding in a disposable copy, compare the result with the stable copy using `cmp context-evidence-graph.pdf CEG-JOURNAL-MANUSCRIPT-V3.9.pdf` from the repository root. The optional layout audit is `python3 -B publication/audit_pdf.py` with Pandoc and PyMuPDF 2.2.

The v3.3 PDF and Typst files remain for historical reference. For an exact v3.3 build use the [original publication tree](https://github.com/OpenIslet/ceg/tree/d5f6dbd15cf02f2b09f465ae662ac2e900b43df8/publication), including its original artwork. Figures 1 and 2 changed in later versions. The historical generator `make_figures.py` reads the retained v3.3 results and writes to `figures-v3.3/` to keep the current inputs intact. It is outside the v3.9 build.
