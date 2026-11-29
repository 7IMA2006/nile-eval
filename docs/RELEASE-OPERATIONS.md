# Using a release diagnostic responsibly

1. Define the product decision and cost of errors. Binary accuracy may be unsuitable for class imbalance or asymmetric harms. This tool does not choose that for you.
2. Freeze train/dev/test groups, labels, candidate model family and policy before testing. Deduplicate/cluster by the real sampling unit. A feature hash is not a real specimen ID.
3. Fit preprocessing on train. Select thresholds on dev. Export exact aligned IDs/predictions, not only successful answers. Keep abstention rows.
4. Evaluate global and predeclared slices. Treat `inconclusive` as no approval, not a missing green check. Approximate intervals depend on independent representative units and cannot prove safety.
5. Archive input/policy hashes and environment with the report. Review actual failure reasons. Deployment is a separate authorized process, absent here.

The CLI exits 0/2/3 for pass/fail/inconclusive; IO/schema errors are different failures, not model verdicts. A failed diagnostic is useful evidence, not a reason to edit the split or drop a slice. New candidate selection after viewing heldout outcomes consumes the test set; obtain a genuinely new evaluation, don't claim the same numbers remain unseen.

## Probability audit limitations

The optional study adds Brier score, clipped binary log loss and equal-width reliability bins/ECE. These describe probabilities but don't calibrate them. Predictions at 0/1 are clipped only inside log loss to avoid infinity; exact probability values still drive Brier/ECE. Empty bins are omitted, counts remain. More or fewer bins can change ECE. No uncertainty interval or hypothesis test for these probability scores is implemented.

## Resource and publication limits

The scalar bootstrap work budget remains 20 million draws × units across checks. One local execution time is evidence, not a latency guarantee. No server, authentication, model registry, distributed jobs, artifact signing, automatic promotion or persistent monitoring exists. Study directories refuse overwrite but are not transactional all-file commits. Verify complete output before relying on it and preserve originals on errors.

CI installs the optional experiment dependencies, builds a wheel, trains on authored numeric data, tests tamper detection/recomputed evidence, and runs the failure diagnostic on Python 3.10/3.12/3.13. This establishes portability of tested flows, not statistical validity of every future use.

## 0.2 verification levels and refit

`python -m nile_eval.artifact STUDY_DIR` verifies only the release diagnostic from its original aligned inputs. It does not check model fitting or probability claims. `python -m nile_eval.artifact STUDY_DIR --data /path/to/pinned-banknote.txt` additionally reruns the source experiment in temporary storage: exact exported inputs, exact model/split/slice/dataset/release claims, finite-float probability diagnostics within 1e-12 absolute/relative tolerance. Original files remain untouched. Timings and environment are excluded. A changed prediction or larger numeric drift fails for human inspection, never silent auto-approval.

Actual retained UCI study refit passed, with aggregate provenance in `evidence/source-refit.json`. This remains same-code/current-library reproduction, not an independent modeling oracle or authenticated historical truth. Adversarial tests prove a changed Brier score can pass release-only verification but must fail source refit. Probability bins, aligned threshold inputs and huge-number policies now fail on invalid contracts instead of yielding false zero ECE or incidental numeric exceptions.

`make check` runs tests and the synthetic diagnostic after installing test extras. Install `.[test,experiment]` to include fitting/refit tests. CI does that on three Python versions. Optional isolated core demo: `docker build -t nile-eval-local .` then `docker run --rm --network none --read-only --tmpfs /tmp:rw,noexec,nosuid,size=128m nile-eval-local`. The container deliberately has no experiment packages and does not imply a model was fitted there. CI builds/runs it separately; local editing had no Docker daemon. See SECURITY.md and docs/adr/0001-refit-not-approval.md.
