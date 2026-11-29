# Nile Eval

A small **paired binary-model release diagnostic** that refuses misaligned examples, split-group overlap, hidden abstention losses and undeclared slices. It reports paired-bootstrap uncertainty and a policy outcome of `pass`, `fail` or `inconclusive`. It does not train or deploy a model, approve production use, or prove fairness/safety.

Python 3.10+ standard library at runtime. Synthetic failure examples plus an opt-in, license-stated real heldout model experiment. Distinct from a model registry or a feature store: this project asks whether aligned baseline/candidate outcomes meet an explicit offline policy, and records the evidence behind that answer.

## Pipeline

```text
labels + independent group IDs + predeclared slices
baseline predictions + candidate predictions
train/dev/test group manifest + release policy
       |
       v
Exact-ID alignment and schema validation
Reject overlap / repeated evaluation groups / undeclared slices
       |
       v
Paired correctness deltas on the SAME units
Abstention counts wrong on fixed-denominator accuracy
Coverage floor checked separately
       |
       v
Global + each declared slice
Paired percentile bootstrap; adjusted nominal tail probability
       |
       v
Policy diagnostic + reasons + input/policy hashes
No deployment or automatic promotion
```

## Run

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e '.[test]'
python -m pytest tests -q
python -m nile_eval.demo --output /tmp/diagnostic.json
```

The demo exits successfully when it catches the **constructed failures**, not when a candidate passes. `evidence/synthetic-release-diagnostic.json` contains two complete runs:

- Candidate gains globally but flips all 40 critical-slice answers wrong. Global improvement does not hide the declared slice regression.
- Candidate answers only 5/200 cases correctly and abstains on the rest. Selective accuracy is 1.0 but coverage is .025 and fixed-denominator accuracy is .025, so the policy fails.

These are deliberately adversarial predictions, not a trained-model benchmark, customer traffic or observed error prevalence. No external dataset, labels or model weights are redistributed.

## Exact input contract

JSON arrays:

```json
[{"id":"unit-1","group":"person-1","label":1,"slices":["critical"]}]
```

Baseline/candidate each use:

```json
[{"id":"unit-1","prediction":1}]
```

`prediction` may be `null` for abstention; otherwise integer 0/1 only. Every prediction ID must occur exactly once and exactly match labels. Missing/extra rows do not silently shrink the evaluation denominator. One evaluation row per independent `group` is required. Multiple observations per person/session must be aggregated or evaluated with a proper clustered method externally; merely renaming correlated rows does not establish independence.

Group split manifest:

```json
{"train":["train-person"],"dev":["dev-person"],"test":["person-1"]}
```

Groups must be disjoint and test groups must equal the evaluation groups exactly. This checks supplied identifiers, not the truth of dataset lineage, hidden duplicate content, pretraining contamination, chronological leakage or who actually trained the models. Empty train/dev declarations are allowed for imported models, but do not establish that no training overlap occurred.

Policy, chosen **before** looking at test outcomes:

```json
{
  "min_units":20,
  "min_coverage":0.9,
  "max_regression":0.02,
  "min_global_gain":0.0,
  "alpha":0.05,
  "bootstrap_samples":2000,
  "seed":42,
  "slices":["critical"]
}
```

No threshold is claimed universally appropriate. `min_units=20` is an example input policy, not a power calculation. Slices must be declared and each row may belong to several. Declared but absent/undersized slices are `inconclusive`, not silently dropped. Slice names are case-sensitive.

```bash
python -m nile_eval --labels labels.json --baseline baseline.json \
  --candidate candidate.json --splits splits.json --policy policy.json \
  --output diagnostic.json
```

Exit codes: 0 policy pass, 2 fail, 3 inconclusive. Contract/IO errors are nonzero exceptions, not a quality verdict. Output uses exclusive creation to avoid overwriting an earlier artifact. A crash can leave a partial file; only successful processing plus parsed JSON/hash checks establishes completion. CLI files are capped at 5 MB each. No network listener or credential handling.

## Metric and decision semantics

`accuracy_all` = correct non-abstained predictions / all units. `selective_accuracy` = correct / answered units, or null at zero coverage. Confusion counts omit abstentions, which are reported separately. Class balance, precision/recall, costs, calibration and multiclass outcomes are not covered by this narrow gate; accuracy can be the wrong metric for a rare positive class.

For each unit, delta is candidate correctness minus baseline correctness, in {-1,0,1}. The implementation resamples **paired deltas**, not separate bootstrap samples for each model. Each check uses a percentile interval. Nominal alpha is divided by the number of predeclared checks (global plus slices), with at least five expected tail draws required and an explicit scalar work budget.

- Global required delta = `min_global_gain`.
- Each slice required delta = `-max_regression`.
- Candidate coverage below its floor fails.
- Entire interval below required delta fails.
- Interval straddles required delta: inconclusive, unless coverage already failed.
- Lower bound at/above required delta: passes that criterion.
- Any failure wins overall; otherwise any inconclusive prevents pass.

With zero required gain, identical predictions pass the *non-regression policy*. This does not show superiority. Bootstrap intervals can collapse to [0,0] or [1,1] in degenerate empirical samples; this is a resampling artifact, **not certainty about unseen data**. Percentile intervals have finite-sample/discrete-data coverage limitations, and dividing alpha does not turn approximate intervals into guaranteed family-wise statistical coverage. No p-value, formal regulatory test, minimum detectable effect or repeated-experiment correction is provided.

## Evidence and reproducibility

Tests verify exact pairing, deterministic reruns, row-order independence, improvement/regression, slice masking, selective-accuracy traps, insufficient samples, interval crossing, group overlap, invalid policies and CLI exit/overwrite behavior. A separate two-unit resampling-support fixture checks the interval endpoints {-1,+1}. CI runs tests and the actual synthetic demo on Python 3.10, 3.12 and 3.13; inspect Actions for verified status.

Input/policy hashes use canonical JSON and sorted IDs, not file bytes. Keep original files and the report. A seed reproduces this implementation in a fixed environment; Python's random algorithms can change across versions, so the report from one version is not an environment lockfile. Hashes are provenance comparisons, not signatures or approval records. The evaluator cannot prove the policy was precommitted; don't tune on the test set and call it held-out.

## Limits

- Binary hard predictions only. No probabilities, model inference, generated-answer judges, RAG faithfulness, medical validation or automated human review.
- Independent representative units and valid labels are assumptions, not checked facts. Caller-supplied split/group metadata can lie.
- No statistical guarantee against repeated test peeking, slice fishing, adaptive candidate selection, dataset shift or hidden confounding.
- At most 10,000 rows, 10 policy slices, 20 row tags and a 20-million resampling-work budget; these are resource guards, not scalability measurements.
- Artifact contains aggregate metrics and hashes, not raw labels/IDs. Inputs can still contain private IDs; protect source files and be aware of small-slice disclosure risk before sharing a report.
- A policy pass is an offline diagnostic. It authorizes no deployment, spending, user communication or production claim. No employer/client experience or certification is claimed.

## Reference

Python's standard-library documentation includes resampling/bootstrap examples and seed reproducibility limits:
https://docs.python.org/3/library/random.html

The release policy and implementation here are original educational code, not a validated statistical package or an endorsed methodology.


## Real experiment and probability/lineage audit

The optional [UCI Banknote study](docs/BANKNOTE.md) adds real model fitting, train-only scaling, exact-feature deduplication, deterministic disjoint train/dev/test splits, dev-only threshold selection, train-defined slices and exported paired predictions. Actual 256-row heldout accuracy: .56640625 weak prior baseline vs .99609375 logistic candidate; **old easy benchmark, not real banknote-security readiness**. Full evidence includes Brier/log-loss/reliability diagnostics and approximate paired intervals. No model is deployed and this does not solve independent Arabic RAG evaluation.

[Release operations](docs/RELEASE-OPERATIONS.md) covers precommitment, test-set reuse, abstention, artifacts, probability limitations and failure handling. `python -m nile_eval.artifact STUDY_DIR` recomputes the diagnostic from stored original aligned inputs; tampering is tested. Optional `.[experiment]` adds sklearn/numpy; the core evaluator stays dependency-free. CI now builds a wheel and fits/audits a genuine small numeric fixture across the three Python versions, without silently downloading public data.

## Release 0.2: source refit, not only report consistency

Optional original-source refit now checks exported predictions/policy/splits plus model settings, dataset/slice claims and probability diagnostics, with documented finite-float tolerance. The retained real banknote study reproduced; an adversarial Brier-score edit that release-only verification cannot detect is rejected by refit. See [release operations](docs/RELEASE-OPERATIONS.md), [decision record](docs/adr/0001-refit-not-approval.md) and [security scope](SECURITY.md). It is same-code reproduction, not independent validation or permission to deploy.

Invalid bins/unaligned threshold inputs and huge numeric policy/probability values fail explicit contracts. `make check` and separate nonroot isolated container CI improve local reproduction; optional experiment tests still require sklearn/numpy. Free tooling and a passing policy do not establish production readiness, secure banknote authentication, calibrated probabilities or independent statistical coverage.
