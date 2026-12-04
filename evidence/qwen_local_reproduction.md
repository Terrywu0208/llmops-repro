# Qwen 1.5B CPU reproduction — 2026-12-04

`Qwen/Qwen2.5-1.5B-Instruct` revision
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306` was downloaded and its
3,087,467,144-byte weight file SHA-256 verified as
`dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`.
The isolated CPU quantization environment produced a W8A8 weight file of
1,778,583,864 bytes (42.4% smaller). llmcompressor selected its data-free
pipeline; do not describe this run as calibrated on the synthetic corpus.

An isolated vLLM CPU/AVX2 process loaded the W8A8 artifact and generated
16 tokens. The same artifact was then temporarily loaded into the existing
Ray consumer. A FastAPI → Kafka → Ray → vLLM request, `What is two plus
two?`, completed with output `Two plus two is four.` and model version
`qwen2.5-1.5b-instruct-w8a8`. The serving pointer was then restored to
SmolLM2. The W8A8 artifact was registered in local MLflow as
`llmops-qwen25-w8a8` version 1 (READY), run
`378c2d15c4074e8cbef27cb2fbefafa1`.

The offline fixed-work benchmark used eight prompts, 32 forced output
tokens per prompt, max four concurrent sequences, two CPU threads, one
warmup, and three rounds. It measured a median 38.62 output tokens/s;
raw rounds are in `qwen_w8a8_fixed_offline.json`. This is not an
end-to-end gateway throughput result, nor a comparison against the
unquantized Qwen model. The small smoke request does not establish model
quality; the original training corpora remain unavailable.
