# Ollama offload comparison: qwen2.5:1.5b

- UTC: 2026-11-30T07:07:28.828142+00:00
- Host: Linux-6.12.85-061285-generic-x86_64-with-glibc2.39
- Complete-response p95 budget: 10.0s (warmup excluded)
- Options: num_ctx=2048, num_predict=96, keep_alive=10m
- GPU telemetry is host-wide, sampled during timed generation; not process attribution.
- Synthetic prompts only. This is a latency smoke test, not clinical or production certification.

| Requested | Observed | Layers requested | Concurrency | Success/Total | P50 s | P95 s | VRAM bytes | Peak GPU % | Pass |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| gpu | cpu | -1 | 1 | 3/3 | 2.340 | 2.714 | 0 | 40 | False |

## Reproduction

`/home/argus/Documents/Therfour/.venv/bin/python benchmarks/ollama_concurrency_benchmark.py --url http://localhost:11435/api/generate --model-tag qwen2.5:1.5b --model-slug qwen2_5-1_5b-q4_k_m --gpu-layers=-1 --concurrency 1 --requests-per-worker 3 --num-predict 96 --representative-turns --output-suffix issue5-no-device-gpu-request`

See [ollama_offload_qwen2_5-1_5b-q4_k_m_issue5-no-device-gpu-request.json](ollama_offload_qwen2_5-1_5b-q4_k_m_issue5-no-device-gpu-request.json) for model digest, metadata/layer count, warmups, raw synthetic responses, errors, residency, and GPU memory peaks.

Positive layer counts are requests, not measured layer counts. Confirm actual offloaded layers in the Ollama server logs. CPU fallback here uses num_gpu=0 on the same server; test a no-device server separately before claiming GPU-failure recovery.
