# Verification

Verified with the current code:
- 12 Python tests passed, including a Phase 1 → Phase 2 workflow on synthetic Arabic abstracts.
- All 5 assigned indices are checked: F4, F26, F48, F70, F92.
- Original texts and grouped splits are unchanged by preprocessing.
- Output tables and charts are saved from `src` functions.
- F48/F70/F92 can be unit-tested with a morphology stub but need external Arabic resources for full-corpus extraction.

Not yet verified:
- Full 2,574-paper Arrow data run, since this build environment cannot install the `datasets` and `pyarrow` dependencies from the package index. The original selected-split Arrow snapshot is bundled and `python -m src.verify` checks it on a properly installed Python 3.11 environment.
- Package installation and notebook execution on the student's Mac.
- Extraction of F92 without a genuine, documented Arabic valence lexicon.

Do not report the five feature values as computed until the real data, model, and lexicon have been run and checked.


Additional notebook checks (offline, synthetic dataset):
- Executed **all 51 Phase 1 cells** on 40 synthetic source records.
- Executed **all 50 Phase 2 cells** against the resulting saved data.
- Both ran to completion without notebook exceptions. This is a code-path check,
  **not** a claim about results on the full 2,574-paper dataset.
- Original Phase 1 results from all three methods were removed from notebook
  outputs; the notebook computes the selected method's counts when run.
