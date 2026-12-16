# Historical type 1 diabetes checks

This directory preserves the stored results behind the [v3.3 paper](../CEG-JOURNAL-MANUSCRIPT-V3.3.pdf). The [pinned source directory](https://github.com/OpenIslet/ceg/tree/d5f6dbd15cf02f2b09f465ae662ac2e900b43df8/t1d) contains the original scripts. The local scripts import the retained v3.3 code from [the historical inputs](../archive/v3.3/) so a later verifier cannot silently change the comparison. The stored JSON files are unchanged.

Run these checks from the repository root with the Python standard library.

```sh
export PYTHONDONTWRITEBYTECODE=1
python3 -B t1d/check_t1d_vignette.py --check CEG-JOURNAL-MANUSCRIPT-V3.3.md
python3 -B t1d/t1d_corpus_metrics.py --check CEG-JOURNAL-MANUSCRIPT-V3.3.md
python3 -B t1d/replay_production_ledger.py --check CEG-JOURNAL-MANUSCRIPT-V3.3.md
python3 -B archive/v3.3/publication/measure_record_size.py --check CEG-JOURNAL-MANUSCRIPT-V3.3.md
```

These checks compare the historical manuscript with stored counts and rebuild its worked example and record-size measurement. The two original pre-export masters and correction ledger were unavailable for a fresh replay. The checks do not establish the accuracy of the underlying sources. See the [current article](../context-evidence-graph.pdf) for the revised vignette in section 5 and the historical limitations in section 6.9.
