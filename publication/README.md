# Building the Context–Evidence Graph paper

[Read the paper](../context-evidence-graph.pdf) · [Manuscript](../manuscript.md) · [Project](../README.md)

## Reproduce the published files

Use CPython 3.12.12, Pandoc 3.10 and Typst 0.15.1. Put the three executables on the command search path. The build uses the fonts distributed with Typst. Run from the project root.

```sh
export PYTHONDONTWRITEBYTECODE=1
python3 -B reproduce.py --pdf
```

The reproduction script verifies the file digests, copies the listed inputs to temporary directories, regenerates the evaluation results, runs the tests and compares the regenerated Typst source, PDF files and chart with the recorded bytes. It performs these checks with and without Python optimization. A different compiler or platform may produce different bytes. For an independent integrity check, obtain the expected digest of [the repository manifest](../SHA256SUMS) from a trusted source.

## Rebuild the article alone

The [build script](build.py) reads [the manuscript source](../CEG-JOURNAL-MANUSCRIPT-V4.md), which is identical to [manuscript.md](../manuscript.md). Pandoc converts the text to [Typst](CEG-JOURNAL-MANUSCRIPT-V4.typ). The [template](template.typ) sets the typography and layout. Figures 1 and 2 are supplied as vector diagrams. Typst regenerates the PDF, PNG and SVG forms of [Figure 3](figures/fig3.typ) from the counts in Table 2.

The following commands overwrite the generated files. Run them from the project root in a disposable copy.

```sh
export PYTHONDONTWRITEBYTECODE=1
python3 -B publication/build.py
(cd publication && shasum -a 256 -c SHA256SUMS)
cmp manuscript.md CEG-JOURNAL-MANUSCRIPT-V4.md
cmp context-evidence-graph.pdf CEG-JOURNAL-MANUSCRIPT-V4.pdf
cmp context-evidence-graph.pdf publication/CEG-JOURNAL-MANUSCRIPT-V4.pdf
```

On systems with GNU coreutils, use `sha256sum -c SHA256SUMS` in the publication directory. The stable links give a separate copy for comparison. The [optional PDF audit](audit_pdf.py) requires PyMuPDF and Pandoc. Run `python3 -B publication/audit_pdf.py` to check fonts, geometry, content, text parity and metadata.

## Check the record sizes

The [measurement script](measure_record_size.py) serializes each of the 34 findings from the abstract sample separately. Run `python3 -B publication/measure_record_size.py --check manuscript.md` to compare the results with [the recorded sizes](record_size.json) and the statements in §7.3. The measurement excludes the surrounding graph and does not estimate token counts.

## Reproduce the corpus analysis

Save the [OpenIslet graph](https://raw.githubusercontent.com/openislet/openislet/main/data/extracted/context_evidence_graph.json) outside this repository. The [counting script](../corpus.py) requires the exact bytes identified by the SHA-256 digest in [the recorded measurements](../corpus.json). The current download can change over time. If the digest differs, obtain the matching file from the repository history. Run from the root of this repository.

```sh
python3 -B corpus.py ../context_evidence_graph.json
```

The script checks the graph against its bibliographic index and verifies the parent document of each outcome. It separates study arms from report contexts and counts restricted outcome entries without assigning them results. It prints the measurements for Table 10. The synthetic and abstract evaluations run independently of this external file.
