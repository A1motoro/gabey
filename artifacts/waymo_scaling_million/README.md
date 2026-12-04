# Recorded Waymo scaling evidence

These are completed local CUDA experiments from 2026-12-01, not a request to rerun school training. See [the report](../../docs/waymo_scaling_million_results.md) for protocol, results and limitations.

- `weights/waymo_nn_lane_n1000000_seed44.npz`: opt-in h256 NumPy model, selected by fixed-validation ADE.
- `scaling_runs.csv`, `scaling_summary.csv`, `scaling_curve.png`: all four sizes and three seeds. The CSV drops machine-specific checkpoint paths; `selected` denotes the exported architecture within each run, not default-model approval.
- `closed_loop_all_seeds.csv`, `closed_loop_scaling_summary.csv`: controlled fixed-policy comparisons; seed standard deviation is not natural-traffic accident-rate uncertainty.
- `provenance.json`: dataset and chunk hashes, counts, subsets, hardware and protocol. The datasets are retained locally.
- `selected_model.json`: validation-only seed selection, weight hash and failed calibration eligibility.
- `validation_checks.json`: historical validation at experiment completion (614 passed), distinct from the publication worktree result (619 passed, 2 skipped). Current PR validation is recorded separately in [the review report](../../docs/pr28_review_validation.md).
- `checksums.json`: SHA256 of the recorded data/model evidence files.

The default predictor weights remain unchanged. Inference uses NumPy and does not require PyTorch, Cloud SDK or a GPU.
