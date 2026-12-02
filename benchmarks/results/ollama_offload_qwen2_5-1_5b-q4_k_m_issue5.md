# Ollama offload comparison: qwen2.5:1.5b

- UTC: 2026-11-30T07:03:53.214935+00:00
- Host: Linux-6.12.85-061285-generic-x86_64-with-glibc2.39
- Complete-response p95 budget: 10.0s (warmup excluded)
- Options: num_ctx=2048, num_predict=96, keep_alive=10m
- GPU telemetry is host-wide, sampled during timed generation; not process attribution.
- Synthetic prompts only. This is a latency smoke test, not clinical or production certification.

| Requested | Observed | Layers requested | Concurrency | Success/Total | P50 s | P95 s | VRAM bytes | Peak GPU % | Pass |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| cpu | cpu | 0 | 1 | 3/3 | 2.044 | 2.419 | 0 | 39 | True |
| cpu | cpu | 0 | 2 | 6/6 | 3.871 | 3.963 | 0 | 37 | True |
| partial | partial | 8 | 1 | 3/3 | 1.640 | 1.782 | 482093301 | 15 | True |
| partial | partial | 8 | 2 | 6/6 | 2.687 | 3.308 | 482093301 | 16 | True |
| gpu | gpu | -1 | 1 | 3/3 | 0.184 | 0.200 | 1108565032 | 58 | True |
| gpu | gpu | -1 | 2 | 6/6 | 0.303 | 0.363 | 1108565032 | 83 | True |

## Reproduction

`/home/argus/Documents/Therfour/.venv/bin/python benchmarks/ollama_concurrency_benchmark.py --model-tag qwen2.5:1.5b --model-slug qwen2_5-1_5b-q4_k_m --gpu-layers 0,8,-1 --concurrency 1,2 --requests-per-worker 3 --num-predict 96 --num-ctx 2048 --representative-turns --latency-budget 10 --output-suffix issue5`

See [ollama_offload_qwen2_5-1_5b-q4_k_m_issue5.json](ollama_offload_qwen2_5-1_5b-q4_k_m_issue5.json) for model digest, metadata/layer count, warmups, raw synthetic responses, errors, residency, and GPU memory peaks.

Positive layer counts are requests, not measured layer counts. Confirm actual offloaded layers in the Ollama server logs. CPU fallback here uses num_gpu=0 on the same server; test a no-device server separately before claiming GPU-failure recovery.
