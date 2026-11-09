# Measured results (all runs, 2026-11-08, this VM: 4 cores / ~8GB shared)

## Model
- Locally trained BPE tokenizer (vocab 1000) on a local corpus; random-init
  GPT-2: n_layer=2, n_embd=128, n_head=4 (head_dim=32), n_positions=128,
  541,184 params. Zero downloads, zero cost. Outputs are token gibberish
  (untrained weights) — the platform, not the model quality, is the demo.

## Clean burst (run 3, single warm actor, v1 model) — evidence/load_test_run3_clean.json
- 24 sent / 24 accepted / 24 succeeded / 0 failed; wall 10.8 s
- Throughput 2.22 req/s; server latency p50 6.69 s, p95 8.88 s
  (enqueue -> result, batches of up to 8 via 50 ms continuous-batching window)
- Warm batch of 8 generated together in ~3.0 s (run 2, batch 1)

## Burst run 1 (autoscaler max 3 replicas, n=60, concurrency 20)
- 60/60 accepted (HTTP 202). Autoscaler scaled 1 -> 2 (depth 19) -> 3
  (depth 59) within seconds.
- Simultaneous cold engine loads exceeded the VM's memory: Ray reported
  workers "killed by the OOM killer"; only 2/61 requests completed.
- Consequence: autoscaler cap lowered 3 -> 2, KV cache 256MB -> 128MB,
  max_num_seqs 16 -> 8.

## Burst run 2 (max 2 replicas, n=24)
- 18 completed, 7 failed with ActorDiedError: a full batch dispatched to
  the still-cold second actor died with it. Scale-up logged at depth 23;
  scale-down followed when the queue drained.
- Fixes applied after run 2: dead-engine actor self-replacement in the
  dispatcher; inference_inflight gauge; autoscaler scale-down now
  requires queue_depth==0 AND inflight==0 (3 consecutive checks).

## Drift + retraining loop (all real)
- Features: every inference writes (prompt_len, output_len, latency_ms,
  cpu_pct) to sqlite; drift job compares first half vs second half.
- Baseline sanity: identical distributions -> Evidently verdict
  drift_detected=false, drift_share=0.0; synthetic shift -> (true, 0.75).
  (Evidently 0.7.23 needed pandas pinned to 2.2.3.)
- Live run on 25 real rows: Evidently drift_detected=true,
  drift_share=1.0 — the reference window contains cold-start rows
  (latency ~67-102 s) vs warm rows (~3-9 s), a genuine telemetry shift.
  Report: evidence/evidently_drift.html (3.8 MB).
- The verdict published a trigger to Kafka topic retraining.triggers;
  retrain_worker consumed it and really trained on the shifted corpus:
  20 AdamW steps, loss 6.6807 -> 4.9998, saved models/tiny-gpt2-v2.
- MLflow: run cb61f310fed445c4b6b19150bf321737 (experiment
  llmops-retraining); registry llmops-tiny-gpt2 now v1/v2/v3 all READY
  (v3 = retrained model, registered from run artifacts runs:/.../tiny-gpt2).
- Consumer detected the reload flag, rebuilt its actor pool on
  tiny-gpt2-v2 automatically ("model reloaded" in consumer log).

## Environment limits observed (honest)
- Host is shared: load average spiked to 14-20 on 4 cores from other
  tenants. vLLM 0.33's EngineCore handshake allows only ~10 s for the
  front-end READY message before asserting on the absent DP-coordinator
  address; under heavy contention engine starts intermittently fail
  (EngineDeadError). Mitigations shipped: engine-start retry x3 in the
  actor, dead-actor replacement, bounded KV cache, replica cap 2.
- Post-retrain (v2) serving through the gateway repeatedly hit that
  startup failure during the contention window; v2 generates standalone
  when the box is quieter (it reached the generation phase in logs).
- Sandbox networking: gRPC over IPv4 is corrupted by the overlay;
  Kafka runs on [::1]:19092 (ZK mode), Ray runs under an LD_PRELOAD
  shim (infra/ipv6_shim.c) that moves its gRPC to native IPv6 loopback.
