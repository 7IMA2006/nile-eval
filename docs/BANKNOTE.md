# Actual heldout experiment: UCI Banknote Authentication

Primary page: https://archive.ics.uci.edu/dataset/267/banknote+authentication
Primary source file: https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt
Attribution: Lohweg, V. (2012). Banknote Authentication [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55P57.
Primary page License HTML declares CC BY 4.0, linking https://creativecommons.org/licenses/by/4.0/legalcode . Follow that source, not looser mirror metadata. Code MIT is separate. Download pin is measured SHA-256, not a publisher signature. No source feature vectors or images are redistributed; aggregate evidence is adapted with attribution.

## Fixed experiment design

- Four finite numeric image-derived features; integer class 0/1. Class numbers are kept as source codes, not interpreted as a security decision.
- 1,372 raw rows, 24 exact feature duplicates removed, 1,348 unique feature rows. Conflicting labels for identical feature vectors fail. This prevents exact-feature duplicates crossing splits, but hidden same-specimen/near-duplicate dependence is not known from the source.
- Group ID is canonical feature-vector hash. Deterministic feature-hash assignment gives 825 train / 267 dev / 256 test. No test-based split retries or threshold retuning.
- Baseline is a **weak prior-only DummyClassifier**, not a competitive tuned incumbent. Candidate is StandardScaler (fit train only) + LogisticRegression(C=1, max_iter=1000, random_state=42).
- Each model's binary threshold is chosen on dev only from .2 through .8; maximize accuracy, ties nearest .5 then lower threshold. Hyperparameters/model family fixed, not searched on test.
- Two slices use variance feature above/below the TRAIN median, not target class or test-picked boundaries. Policy: minimum 30 independent units, coverage 1, global non-regression, slice regression tolerance .02, nominal family alpha .05, 3,000 paired resamples, seed 42.
- This policy was encoded before executing this experiment in this workflow. The program cannot authenticate precommitment or stop an operator peeking at test outcomes.

## Observed result, not broad performance

Test accuracy: prior baseline 0.56640625, candidate 0.99609375 on 256 rows. Paired delta .4296875, approximate interval [.35546875,.5]. Both declared slices pass the chosen policy (124 low-variance and 132 high-variance rows). The policy diagnostic is `pass`; **no model was deployed or authorized**.

Candidate Brier .0055243 and clipped log loss .0340406; baseline Brier .2456911 and log loss .6845061. Ten equal-width-bin ECE: candidate .0273013, baseline .0100426. The weak baseline can have smaller ECE despite far worse accuracy: ECE alone is not predictive quality and depends on binning/sample size. Reliability-bin counts are in evidence, not a claim of calibrated correctness.

This old small benchmark is easy for a linear model; near-perfect accuracy is not evidence of authenticating modern banknotes, image robustness, fraud detection, cross-device generalization or security readiness. Only extracted numeric features are modeled; no image pipeline is implemented. The unknown specimen grouping limits independence claims. There is one heldout split and one candidate, not repeated independent replication or comparison against strong published methods.

## Reproduce and audit

```bash
pip install -e '.[experiment]'
python -m nile_eval.download /tmp/banknote.txt
python -m nile_eval.banknote --data /tmp/banknote.txt --output-dir /tmp/banknote-study
python -m nile_eval.artifact /tmp/banknote-study
```

Output directory must not exist. Interrupted output is inspectable but incomplete; use a new directory after review. Files contain aligned test labels/predictions, group-only split manifest, policy and the full study report. No executable model is serialized. `artifact` reruns the evaluator from those files and compares the whole release report. This verifies internal consistency in that environment, not a signature or independent label audit. Source/model experiment hashes and environment versions are recorded. Keep files private where a real dataset requires it; test labels can leak benchmark answers if casually shared.

The full real-source experiment ran locally; hosted CI uses a deterministic authored numeric fixture for real fitting/audit plus the synthetic failure demo, with no data download dependency. Optional sklearn/numpy versions are recorded but not globally locked, so library updates can change learned outputs. Reproduce exact metrics with the recorded environment. Runtime evaluator remains standard library only.
