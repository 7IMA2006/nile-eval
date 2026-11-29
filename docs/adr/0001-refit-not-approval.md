# ADR 0001: release recomputation is not source refitting

Status: accepted.

Decision: maintain two explicit verification levels. `verify_study` recomputes the paired release from the aligned labels/predictions/groups/policy. It cannot detect invented model descriptions or calibration claims outside that release. Optional source refit rebuilds the entire pinned banknote experiment in a temporary directory and compares all exported inputs exactly, model/settings/dataset/slices/release exactly and probability diagnostics with finite-float absolute/relative tolerance 1e-12. Timing and environment are excluded deliberately. This is same-code refit, not an independent model implementation or source-author authentication.

Why: a consistent release report could accompany fabricated probability diagnostics. A new adversarial test changes only Brier score: release-only check passes, refit must fail. Tolerance accommodates floating operations but does not relax type/shape/ID equality or predictions. A legitimate library change that alters results is a review event, not grounds to auto-widen tolerance or overwrite evidence.

Statistical scope: one row per caller-declared independent group, one predeclared family of accuracy checks, paired percentile intervals with adjusted nominal alpha. No finite-sample coverage guarantee, sequential-testing correction or correctness of group lineage is established. Old small banknote data and a weak baseline do not validate security/fraud use. A pass grants no deployment authority.

Operational scope: CPU work budget and file byte cap are local safeguards, not a hostile-input sandbox. No distributed experiment runner, model registry, online monitor or production promotion is implemented. Containerized synthetic demo is separate from optional sklearn refit. Mutable base tags/build tooling are not a hermetic environment.
