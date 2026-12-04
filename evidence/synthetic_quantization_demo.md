# CPU W8A8 quantization demonstration — 2026-12-04

The isolated `/home/llmops-quant-venv` environment used CPU PyTorch
2.14.0+cpu, llmcompressor 0.15.0, compressed-tensors 0.20.1, and
transformers 5.21.0. It is separate from the serving environment.

The original SmolLM2-135M-Instruct checkpoint was converted to a W8A8
compressed-tensors artifact. Its `model.safetensors` decreased from
269,060,552 bytes to 163,226,688 bytes (39.3% smaller on disk).
An isolated vLLM CPU/AVX2 process loaded the quantized artifact and
generated 16 tokens from `The capital of France is`, beginning with
` Paris, the city...`.

The script was supplied with generated synthetic corpus text. However,
llmcompressor reported `DataFreePipeline` for this dynamic W8A8 recipe:
the log does not support claiming that calibration used those examples.
The size reduction is a disk-size measurement, not a RAM, latency, speed,
or quality claim. The smoke generation establishes basic compatibility only.

## Offline engine comparison

On the Intel Core Ultra 7 355 WSL2 host, vLLM 0.33 CPU, float32 compute,
OMP/MKL threads 2, `max_num_seqs=4`, prefix caching off, and greedy
generation, the benchmark warmed each engine and generated exactly 32
tokens for each of eight fixed raw prompts per round (EOS ignored). It
ran three rounds for the original model, three for W8A8, then three for
the original again. Other local services and the Qwen download were active;
the host was not isolated.

| Model | Median output tokens/s | Model weight file |
|---|---:|---:|
| Original, initial | 94.59 | 269,060,552 bytes |
| W8A8 | 156.63 | 163,226,688 bytes |
| Original, repeat | 95.41 | 269,060,552 bytes |

The W8A8 median was 64.2% higher than the repeated original baseline. This
is an offline, fixed-work engine comparison, not end-to-end gateway load.
For the forced-length outputs, 0/8 texts exactly matched the original;
the two original runs matched 8/8. On the repository's 12 deterministic
tasks using vLLM chat prompts and normal EOS handling, both configurations
passed the same 9/12 tasks. This small suite does not establish equivalent
quality and should not be described as lossless.

Raw measurements are `smollm2_base_fixed_offline.json`,
`smollm2_w8a8_fixed_offline.json`, and
`smollm2_base_fixed_repeat_offline.json`; the scored task results are
`smollm2_base_vllm_tasks.json` and `smollm2_w8a8_vllm_tasks.json`.
