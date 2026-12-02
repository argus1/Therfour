# Piper TensorRT pilot benchmark

Status: blocked
Conversion: blocked
Blocker: [11/30/2026-06:17:27] [E] Error[4]: ITensor::getDimensions: Error Code 4: API Usage Error (Network input scales is a shape tensor and must have type Int32 or Int64. Type is Float. In demandAndResolveInputTensor at /_src/optimizer/shapeof/graphShapeAnalyzer.cpp:1816) (full native diagnostics in JSON)
Baseline: piper_cpu_subprocess (success)
Baseline metrics: {"valid_count": 9, "attempt_count": 9, "mean_e2e_latency_ms": 2993.9859138887387, "median_e2e_latency_ms": 2961.8868399993517}
TensorRT: blocked; metrics: null
Optimized quality: blocked

| Baseline passage | Run | E2E ms | Device peak MiB | Device delta MiB | Valid |
|---|---:|---:|---:|---:|---|
| appointment | 1 | 2980.66 | 1715.0 | 0.0 | True |
| appointment | 2 | 2903.93 | 1715.0 | 0.0 | True |
| appointment | 3 | 2695.06 | 1715.0 | 0.0 | True |
| number_date | 1 | 2923.72 | 1715.0 | 0.0 | True |
| number_date | 2 | 2727.79 | 1715.0 | 0.0 | True |
| number_date | 3 | 2961.89 | 1715.0 | 0.0 | True |
| long_question | 1 | 3246.47 | 1715.0 | 0.0 | True |
| long_question | 2 | 3252.93 | 1715.0 | 0.0 | True |
| long_question | 3 | 3253.42 | 1715.0 | 0.0 | True |

No speedup claimed. Compare current CPU subprocess, not an invented CUDA baseline.
End-to-end synthesis includes process/model startup; conversion and ASR are excluded.
GPU memory is total physical device 0 used MiB, including unrelated processes; 100 ms sampling can miss peaks.
WER is an ASR proxy, not a perceptual quality or equivalence guarantee.

Machine fingerprint and conversion identity: see sibling JSON report.
