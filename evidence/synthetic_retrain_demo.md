# Synthetic retraining workflow — 2026-12-04

This is an isolated functional demonstration using generated text, not real
customer data or evidence of a business outcome. The serving model and its
`data/active_model.txt` were not changed.

- Data: `scripts/make_synthetic_demo_data.py` generated 64 original-domain
  lines, 64 shifted-domain training lines, and 32 distinct shifted holdout
  lines. The original-domain evaluation uses 40 lines. This small synthetic
  set is not representative of production traffic.
- Trigger: a message on Kafka topic `llmops.synthetic-demo.retraining` was
  consumed by a separate worker with isolated model and data directories.
- Model: SmolLM2-135M-Instruct, CPU, LoRA rank 8, 30 training steps.
- Shifted holdout perplexity: 567.14 before, 386.80 after (31.8% lower).
  Original-domain perplexity: 896.46 before, 847.57 after. The incumbent
  and forgetting checks passed under the repository's configured thresholds.
- Task gate: candidate 10/12 versus base 10/12, so no measured regression
  on this small deterministic suite.
- MLflow: experiment `llmops-synthetic-demo`, run
  `7a8ba66199484d6ab2f1eb98b8f03bdf`, registry model
  `llmops-synthetic-demo-smollm2`, version 1, status READY.
- The candidate was promoted only inside the isolated demo data directory.
  A passing synthetic gate does not establish safety or quality on real data.

## Drift-to-retraining check

The separate Evidently job was then run against its synthetic fallback
telemetry (60 generated rows). It reported drift share 0.75 and published a
trigger to the isolated demo topic. The demo worker consumed the actual
`source=synthetic`, `reason=data_drift` message, ran training and all gates,
and registered isolated demo version 2; its task score remained 10/12 versus
10/12 for the base. The production model pointer remained unchanged.
