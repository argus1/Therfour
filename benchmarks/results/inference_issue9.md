# Inference benchmark — CPU vs NVIDIA

UTC: 2026-11-30T12:20:44.371152+00:00

Status: PASS

Stage-separated, closed-loop synthetic requests; not end-to-end call capacity.
Cold = fresh worker setup + first inference (disk/OS caches may be warm).
First response: STT first nonempty segment; LLM first content token; TTS full waveform.

| Stage | Device | C | Cold s | Warm p50 s | Warm p95 s | First p50 s | OK/total | req/s | units/s | GPU peak % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stt | cpu | 1 | 13.303 | 6.443 | 7.140 | 6.443 | 4/4 | 0.152 | 0.609 | 42.000 |
| stt | cpu | 2 | 13.303 | 15.262 | 18.660 | 15.262 | 4/4 | 0.126 | 0.506 | 40.000 |
| stt | cuda | 1 | 8.181 | 0.200 | 0.232 | 0.198 | 4/4 | 4.791 | 19.162 | 69.000 |
| stt | cuda | 2 | 8.181 | 0.304 | 0.397 | 0.304 | 4/4 | 6.210 | 24.840 | 80.000 |
| llm | cpu | 1 | 4.722 | 1.608 | 1.762 | 0.263 | 4/4 | 0.616 | 12.013 | 33.000 |
| llm | cpu | 2 | 4.722 | 2.099 | 2.351 | 0.188 | 4/4 | 0.909 | 17.493 | 38.000 |
| llm | cuda | 1 | 3.566 | 0.116 | 0.132 | 0.015 | 4/4 | 8.540 | 162.259 | 56.000 |
| llm | cuda | 2 | 3.566 | 0.162 | 0.183 | 0.022 | 4/4 | 11.702 | 231.124 | 56.000 |
| tts | cpu | 1 | 62.829 | 42.857 | 44.863 | 42.857 | 4/4 | 0.023 | 0.042 | 46.000 |
| tts | cpu | 2 | 62.829 | 42.685 | 145.459 | 42.685 | 4/4 | 0.024 | 0.044 | 50.000 |
| tts | cuda | 1 | 68.681 | 0.362 | 0.403 | 0.362 | 4/4 | 2.704 | 4.838 | 68.000 |
| tts | cuda | 2 | 68.681 | 0.655 | 0.677 | 0.655 | 4/4 | 2.999 | 5.365 | 76.000 |

Units/s: STT input audio seconds, LLM generated tokens, TTS output audio seconds.
GPU peaks are host-wide polling estimates, not process attribution; N/A is unknown.
CPU/CUDA share payload order/count, float32 STT, model IDs, seed, decoding settings, and batch=1.
F5 is serialized as in the application; concurrency includes lock wait, not model batching.
Finite profiles measure sustained-window throughput; small runs are demos, not capacity claims.

## Reproduction

```bash
/home/argus/Documents/Therfour/.venv/bin/python /home/argus/Documents/Therfour/benchmarks/inference_benchmark.py --audio benchmarks/results/issue9/reference.wav --reference-text 'Take a deep breath. Small steps can help. Drink a glass of water and step outside.' --whisper-model benchmarks/results/issue9/cache/whisper-small --allow-model-unload --concurrency 1 2 --requests 4 --warmup 1 --nfe-step 8 --cpu-threads 4 --request-timeout 600 --output-prefix benchmarks/results/inference_issue9
```
