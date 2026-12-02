# Whisper device benchmark

Success: **True**

Command: /usr/local/bin/python /workspace/benchmarks/whisper_device_benchmark.py --models base small --devices cpu cuda --durations 4 12 --languages en es --samples en=/samples/en.wav --samples es=/samples/es.wav --repeats 3 --output-prefix /app/benchmarks/results/whisper_device_issue6

Sequential, local-only, mono 16 kHz repeat/crop. One load per model/device; load time includes local cache resolution. CPU int8 may be reported as int8_float32. no warmup: first decode includes cold-start costs. Latency includes language detection and complete generator consumption, excludes file decoding and telemetry setup/teardown. Polling overhead remains. RTF = latency / actual audio seconds. Auto-detected language is reported against expected language; no WER/accuracy claim. Aggregates use successful runs only, linear-interpolated p50/p95; default one repeat is a smoke test, not a tail estimate.

## Metadata and inputs

```json
{
  "args": {
    "models": [
      "base",
      "small"
    ],
    "devices": [
      "cpu",
      "cuda"
    ],
    "durations": [
      4.0,
      12.0
    ],
    "languages": [
      "en",
      "es"
    ],
    "samples": [
      "en=/samples/en.wav",
      "es=/samples/es.wav"
    ],
    "repeats": 3,
    "output_prefix": "/app/benchmarks/results/whisper_device_issue6",
    "local_cache": null,
    "device_index": 0,
    "cpu_threads": 4,
    "gpu_poll_interval": 0.1,
    "sample_paths": {
      "en": "/samples/en.wav",
      "es": "/samples/es.wav"
    }
  },
  "metadata": {
    "python": "3.11.18 (main, Nov 24 2026, 05:00:19) [GCC 14.2.0]",
    "platform": "Linux-6.12.85-061285-generic-x86_64-with-glibc2.41",
    "machine": "x86_64",
    "logical_cpus": 8,
    "packages": {
      "faster-whisper": "1.2.1",
      "ctranslate2": "4.9.1",
      "numpy": "2.4.6",
      "av": "18.1.1",
      "huggingface-hub": "2.5.0"
    },
    "nvidia": {
      "rows": [
        [
          "0",
          "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
          "NVIDIA GeForce RTX 2080 Ti",
          "595.99.02",
          "11264"
        ]
      ],
      "columns": [
        "index",
        "uuid",
        "name",
        "driver_version",
        "memory_total_mib"
      ]
    },
    "linux_hardware": {
      "cpuinfo": "processor\t: 0\nvendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 60\nmodel name\t: Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz\nstepping\t: 3\nmicrocode\t: 0x28\ncpu MHz\t\t: 3093.239\ncache size\t: 8192 KB\nphysical id\t: 0\nsiblings\t: 8\ncore id\t\t: 0\ncpu cores\t: 4\napicid\t\t: 0\ninitial apicid\t: 0\nfpu\t\t: yes\nfpu_exception\t: yes\ncpuid level\t: 13\nwp\t\t: yes\nflags\t\t: fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc arch_perfmon pebs bts rep_good nopl xtopology nonstop_tsc cpuid aperfmperf pni pclmulqdq dtes64 monitor ds_cpl vmx smx est tm2 ssse3 sdbg fma cx16 xtpr pdcm pcid sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c rdrand lahf_lm abm cpuid_fault epb pti ssbd ibrs ibpb stibp tpr_shadow flexpriority ept vpid ept_ad fsgsbase tsc_adjust bmi1 avx2 smep bmi2 erms invpcid xsaveopt dtherm ida arat pln pts vnmi md_clear flush_l1d\nvmx flags\t: vnmi preemption_timer invvpid ept_x_only ept_ad ept_1gb flexpriority tsc_offset vtpr mtf vapic ept vpid unrestricted_guest ple shadow_vmcs\nbugs\t\t: cpu_meltdown spectre_v1 spectre_v2 spec_store_bypass l1tf mds swapgs itlb_multihit srbds mmio_unknown vmscape\nbogomips\t: 7183.35\nclflush size\t: 64\ncache_alignment\t: 64\naddress sizes\t: 39 bits physical, 48 bits virtual\npower management:\n\nprocessor\t: 1\nvendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 60\nmodel name\t: Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz\nstepping\t: 3\nmicrocode\t: 0x28\ncpu MHz\t\t: 3094.828\ncache size\t: 8192 KB\nphysical id\t: 0\nsiblings\t: 8\ncore id\t\t: 1\ncpu cores\t: 4\napicid\t\t: 2\ninitial apicid\t: 2\nfpu\t\t: yes\nfpu_exception\t: yes\ncpuid level\t: 13\nwp\t\t: yes\nflags\t\t: fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc arch_perfmon pebs bts rep_good nopl xtopology nonstop_tsc cpuid aperfmperf pni pclmulqdq dtes64 monitor ds_cpl vmx smx est tm2 ssse3 sdbg fma cx16 xtpr pdcm pcid sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c rdrand lahf_lm abm cpuid_fault epb pti ssbd ibrs ibpb stibp tpr_shadow flexpriority ept vpid ept_ad fsgsbase tsc_adjust bmi1 avx2 smep bmi2 erms invpcid xsaveopt dtherm ida arat pln pts vnmi md_clear flush_l1d\nvmx flags\t: vnmi preemption_timer invvpid ept_x_only ept_ad ept_1gb flexpriority tsc_offset vtpr mtf vapic ept vpid unrestricted_guest ple shadow_vmcs\nbugs\t\t: cpu_meltdown spectre_v1 spectre_v2 spec_store_bypass l1tf mds swapgs itlb_multihit srbds mmio_unknown vmscape\nbogomips\t: 7183.35\nclflush size\t: 64\ncache_alignment\t: 64\naddress sizes\t: 39 bits physical, 48 bits virtual\npower management:\n\nprocessor\t: 2\nvendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 60\nmodel name\t: Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz\nstepping\t: 3\nmicrocode\t: 0x28\ncpu MHz\t\t: 3593.534\ncache size\t: 8192 KB\nphysical id\t: 0\nsiblings\t: 8\ncore id\t\t: 2\ncpu cores\t: 4\napicid\t\t: 4\ninitial apicid\t: 4\nfpu\t\t: yes\nfpu_exception\t: yes\ncpuid level\t: 13\nwp\t\t: yes\nflags\t\t: fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc arch_perfmon pebs bts rep_good nopl xtopology nonstop_tsc cpuid aperfmperf pni pclmulqdq dtes64 monitor ds_cpl vmx smx est tm2 ssse3 sdbg fma cx16 xtpr pdcm pcid sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c rdrand lahf_lm abm cpuid_fault epb pti ssbd ibrs ibpb stibp tpr_shadow flexpriority ept vpid ept_ad fsgsbase tsc_adjust bmi1 avx2 smep bmi2 erms invpcid xsaveopt dtherm ida arat pln pts vnmi md_clear flush_l1d\nvmx flags\t: vnmi preemption_timer invvpid ept_x_only ept_ad ept_1gb flexpriority tsc_offset vtpr mtf vapic ept vpid unrestricted_guest ple shadow_vmcs\nbugs\t\t: cpu_meltdown spectre_v1 spectre_v2 spec_store_bypass l1tf mds swapgs itlb_multihit srbds mmio_unknown vmscape\nbogomips\t: 7183.35\nclflush size\t: 64\ncache_alignment\t: 64\naddress sizes\t: 39 bits physical, 48 bits virtual\npower management:\n\nprocessor\t: 3\nvendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 60\nmodel name\t: Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz\nstepping\t: 3\nmicrocode\t: 0x28\ncpu MHz\t\t: 3098.854\ncache size\t: 8192 KB\nphysical id\t: 0\nsiblings\t: 8\ncore id\t\t: 3\ncpu cores\t: 4\napicid\t\t: 6\ninitial apicid\t: 6\nfpu\t\t: yes\nfpu_exception\t: yes\ncpuid level\t: 13\nwp\t\t: yes\nflags\t\t: fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc arch_perfmon pebs bts rep_good nopl xtopology nonstop_tsc cpuid aperfmperf pni pclmulqdq dtes64 monitor ds_cpl vmx smx est tm2 ssse3 sdbg fma cx16 xtpr pdcm pcid sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c rdrand lahf_lm abm cpuid_fault epb pti ssbd ibrs ibpb stibp tpr_shadow flexpriority ept vpid ept_ad fsgsbase tsc_adjust bmi1 avx2 smep bmi2 erms invpcid xsaveopt dtherm ida arat pln pts vnmi md_clear flush_l1d\nvmx flags\t: vnmi preemption_timer invvpid ept_x_only ept_ad ept_1gb flexpriority tsc_offset vtpr mtf vapic ept vpid unrestricted_guest ple shadow_vmcs\nbugs\t\t: cpu_meltdown spectre_v1 spectre_v2 spec_store_bypass l1tf mds swapgs itlb_multihit srbds mmio_unknown vmscape\nbogomips\t: 7183.35\nclflush size\t: 64\ncache_alignment\t: 64\naddress sizes\t: 39 bits physical, 48 bits virtual\npower management:\n\nprocessor\t: 4\nvendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 60\nmodel name\t: Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz\nstepping\t: 3\nmicrocode\t: 0x28\ncpu MHz\t\t: 3594.392\ncache size\t: 8192 KB\nphysical id\t: 0\nsiblings\t: 8\ncore id\t\t: 0\ncpu cores\t: 4\napicid\t\t: 1\ninitial apicid\t: 1\nfpu\t\t: yes\nfpu_exception\t: yes\ncpuid level\t: 13\nwp\t\t: yes\nflags\t\t: fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc arch_perfmon pebs bts rep_good nopl xtopology nonstop_tsc cpuid aperfmperf pni pclmulqdq dtes64 monitor ds_cpl vmx smx est tm2 ssse3 sdbg fma cx16 xtpr pdcm pcid sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c rdrand lahf_lm abm cpuid_fault epb pti ssbd ibrs ibpb stibp tpr_shadow flexpriority ept vpid ept_ad fsgsbase tsc_adjust bmi1 avx2 smep bmi2 erms invpcid xsaveopt dtherm ida arat pln pts vnmi md_clear flush_l1d\nvmx flags\t: vnmi preemption_timer invvpid ept_x_only ept_ad ept_1gb flexpriority tsc_offset vtpr mtf vapic ept vpid unrestricted_guest ple shadow_vmcs\nbugs\t\t: cpu_meltdown spectre_v1 spectre_v2 spec_store_bypass l1tf mds swapgs itlb_multihit srbds mmio_unknown vmscape\nbogomips\t: 7183.35\nclflush size\t: 64\ncache_alignment\t: 64\naddress sizes\t: 39 bits physical, 48 bits virtual\npower management:\n\nprocessor\t: 5\nvendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 60\nmodel name\t: Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz\nstepping\t: 3\nmicrocode\t: 0x28\ncpu MHz\t\t: 3616.555\ncache size\t: 8192 KB\nphysical id\t: 0\nsiblings\t: 8\ncore id\t\t: 1\ncpu cores\t: 4\napicid\t\t: 3\ninitial apicid\t: 3\nfpu\t\t: yes\nfpu_exception\t: yes\ncpuid level\t: 13\nwp\t\t: yes\nflags\t\t: fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc arch_perfmon pebs bts rep_good nopl xtopology nonstop_tsc cpuid aperfmperf pni pclmulqdq dtes64 monitor ds_cpl vmx smx est tm2 ssse3 sdbg fma cx16 xtpr pdcm pcid sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c rdrand lahf_lm abm cpuid_fault epb pti ssbd ibrs ibpb stibp tpr_shadow flexpriority ept vpid ept_ad fsgsbase tsc_adjust bmi1 avx2 smep bmi2 erms invpcid xsaveopt dtherm ida arat pln pts vnmi md_clear flush_l1d\nvmx flags\t: vnmi preemption_timer invvpid ept_x_only ept_ad ept_1gb flexpriority tsc_offset vtpr mtf vapic ept vpid unrestricted_guest ple shadow_vmcs\nbugs\t\t: cpu_meltdown spectre_v1 spectre_v2 spec_store_bypass l1tf mds swapgs itlb_multihit srbds mmio_unknown vmscape\nbogomips\t: 7183.35\nclflush size\t: 64\ncache_alignment\t: 64\naddress sizes\t: 39 bits physical, 48 bits virtual\npower management:\n\nprocessor\t: 6\nvendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 60\nmodel name\t: Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz\nstepping\t: 3\nmicrocode\t: 0x28\ncpu MHz\t\t: 3097.693\ncache size\t: 8192 KB\nphysical id\t: 0\nsiblings\t: 8\ncore id\t\t: 2\ncpu cores\t: 4\napicid\t\t: 5\ninitial apicid\t: 5\nfpu\t\t: yes\nfpu_exception\t: yes\ncpuid level\t: 13\nwp\t\t: yes\nflags\t\t: fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc arch_perfmon pebs bts rep_good nopl xtopology nonstop_tsc cpuid aperfmperf pni pclmulqdq dtes64 monitor ds_cpl vmx smx est tm2 ssse3 sdbg fma cx16 xtpr pdcm pcid sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c rdrand lahf_lm abm cpuid_fault epb pti ssbd ibrs ibpb stibp tpr_shadow flexpriority ept vpid ept_ad fsgsbase tsc_adjust bmi1 avx2 smep bmi2 erms invpcid xsaveopt dtherm ida arat pln pts vnmi md_clear flush_l1d\nvmx flags\t: vnmi preemption_timer invvpid ept_x_only ept_ad ept_1gb flexpriority tsc_offset vtpr mtf vapic ept vpid unrestricted_guest ple shadow_vmcs\nbugs\t\t: cpu_meltdown spectre_v1 spectre_v2 spec_store_bypass l1tf mds swapgs itlb_multihit srbds mmio_unknown vmscape\nbogomips\t: 7183.35\nclflush size\t: 64\ncache_alignment\t: 64\naddress sizes\t: 39 bits physical, 48 bits virtual\npower management:\n\nprocessor\t: 7\nvendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 60\nmodel name\t: Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz\nstepping\t: 3\nmicrocode\t: 0x28\ncpu MHz\t\t: 3092.865\ncache size\t: 8192 KB\nphysical id\t: 0\nsiblings\t: 8\ncore id\t\t: 3\ncpu cores\t: 4\napicid\t\t: 7\ninitial apicid\t: 7\nfpu\t\t: yes\nfpu_exception\t: yes\ncpuid level\t: 13\nwp\t\t: yes\nflags\t\t: fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc arch_perfmon pebs bts rep_good nopl xtopology nonstop_tsc cpuid aperfmperf pni pclmulqdq dtes64 monitor ds_cpl vmx smx est tm2 ssse3 sdbg fma cx16 xtpr pdcm pcid sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c rdrand lahf_lm abm cpuid_fault epb pti ssbd ibrs ibpb stibp tpr_shadow flexpriority ept vpid ept_ad fsgsbase tsc_adjust bmi1 avx2 smep bmi2 erms invpcid xsaveopt dtherm ida arat pln pts vnmi md_clear flush_l1d\nvmx flags\t: vnmi preemption_timer invvpid ept_x_only ept_ad ept_1gb flexpriority tsc_offset vtpr mtf vapic ept vpid unrestricted_guest ple shadow_vmcs\nbugs\t\t: cpu_meltdown spectre_v1 spectre_v2 spec_store_bypass l1tf mds swapgs itlb_multihit srbds mmio_unknown vmscape\nbogomips\t: 7183.35\nclflush size\t: 64\ncache_alignment\t: 64\naddress sizes\t: 39 bits physical, 48 bits virtual\npower management:\n\n",
      "meminfo": "MemTotal:       32785676 kB\nMemFree:        10552596 kB\nMemAvailable:   20720044 kB\nBuffers:          911332 kB\nCached:          8552544 kB\nSwapCached:            0 kB\nActive:         14362300 kB\nInactive:        6046296 kB\nActive(anon):   10463220 kB\nInactive(anon):        0 kB\nActive(file):    3899080 kB\nInactive(file):  6046296 kB\nUnevictable:       12768 kB\nMlocked:           12768 kB\nSwapTotal:       2097148 kB\nSwapFree:        2097148 kB\nZswap:                 0 kB\nZswapped:              0 kB\nDirty:               776 kB\nWriteback:             0 kB\nAnonPages:      10957556 kB\nMapped:          1888236 kB\nShmem:            146580 kB\nKReclaimable:     685272 kB\nSlab:             929224 kB\nSReclaimable:     523108 kB\nSUnreclaim:       406116 kB\nKernelStack:       31840 kB\nPageTables:       101728 kB\nSecPageTables:         0 kB\nNFS_Unstable:          0 kB\nBounce:                0 kB\nWritebackTmp:          0 kB\nCommitLimit:    18489984 kB\nCommitted_AS:   38428496 kB\nVmallocTotal:   34359738367 kB\nVmallocUsed:      144392 kB\nVmallocChunk:          0 kB\nPercpu:             9088 kB\nHardwareCorrupted:     0 kB\nAnonHugePages:         0 kB\nShmemHugePages:        0 kB\nShmemPmdMapped:        0 kB\nFileHugePages:         0 kB\nFilePmdMapped:         0 kB\nUnaccepted:            0 kB\nHugePages_Total:       0\nHugePages_Free:        0\nHugePages_Rsvd:        0\nHugePages_Surp:        0\nHugepagesize:       2048 kB\nHugetlb:               0 kB\nDirectMap4k:      985388 kB\nDirectMap2M:    24100864 kB\nDirectMap1G:     9437184 kB\n"
    },
    "pid": 196807,
    "environment": {
      "CUDA_VISIBLE_DEVICES": null,
      "LD_LIBRARY_PATH": "/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64",
      "OMP_NUM_THREADS": null,
      "HF_HOME": "/app/.cache/huggingface",
      "HF_HUB_CACHE": null
    },
    "ctranslate2_cuda_device_count": 1
  },
  "sources": {
    "en": {
      "path": "/samples/en.wav",
      "sha256": "4e7a3c0acb11250dd4252093fb93cf298822c369d16ba574ab469cb67c89273b",
      "source_duration_s": 7.48475
    },
    "es": {
      "path": "/samples/es.wav",
      "sha256": "48566dcaa919d11ab9a2d01657566ddad49c384f236c360bfdbc128c59b0a21b",
      "source_duration_s": 9.427125
    }
  }
}
```

## Results

| Model | Device | Type | Load s | Language | Audio s | OK/failed | p50/p95 s | p50/p95 RTF |
|---|---|---|---|---|---|---|---|---|
| base | cpu | int8 | 0.7792835359996388 | en | 4.0 | 3/0 | 1.7811701800001174/2.977623150100044 | 0.44529254500002935/0.744405787525011 |
| base | cpu | int8 | 0.7792835359996388 | en | 12.0 | 3/0 | 1.9707181560006575/2.010698197200509 | 0.16422651300005478/0.1675581831000424 |
| base | cpu | int8 | 0.7792835359996388 | es | 4.0 | 3/0 | 1.714823496999088/1.7352857692003454 | 0.428705874249772/0.43382144230008635 |
| base | cpu | int8 | 0.7792835359996388 | es | 12.0 | 3/0 | 2.051950431001387/2.062552592099928 | 0.1709958692501156/0.171879382674994 |
| base | cuda | float16 | 0.4242098340000666 | en | 4.0 | 3/0 | 0.0988316129987652/3.310128803100451 | 0.0247079032496913/0.8275322007751128 |
| base | cuda | float16 | 0.4242098340000666 | en | 12.0 | 3/0 | 0.1623638810015109/0.16823940049926023 | 0.013530323416792575/0.01401995004160502 |
| base | cuda | float16 | 0.4242098340000666 | es | 4.0 | 3/0 | 0.13741028399999777/0.1515278685006706 | 0.03435257099999944/0.03788196712516765 |
| base | cuda | float16 | 0.4242098340000666 | es | 12.0 | 3/0 | 0.15648552399943583/0.15685167010105944 | 0.013040460333286319/0.01307097250842162 |
| small | cpu | int8 | 10.253449243999057 | en | 4.0 | 3/0 | 5.652498782999828/6.000956366700848 | 1.413124695749957/1.500239091675212 |
| small | cpu | int8 | 10.253449243999057 | en | 12.0 | 3/0 | 6.256995380999797/6.300530889299443 | 0.5214162817499831/0.5250442407749536 |
| small | cpu | int8 | 10.253449243999057 | es | 4.0 | 3/0 | 5.714701552000406/5.831164962100592 | 1.4286753880001015/1.457791240525148 |
| small | cpu | int8 | 10.253449243999057 | es | 12.0 | 3/0 | 6.251168484999653/6.384366270999453 | 0.5209307070833044/0.5320305225832878 |
| small | cuda | float16 | 0.5968969139994442 | en | 4.0 | 3/0 | 0.18246470099984435/0.2029830449999281 | 0.04561617524996109/0.05074576124998202 |
| small | cuda | float16 | 0.5968969139994442 | en | 12.0 | 3/0 | 0.32082336300118186/0.32596562010021446 | 0.026735280250098487/0.02716380167501787 |
| small | cuda | float16 | 0.5968969139994442 | es | 4.0 | 3/0 | 0.1885666010002751/0.18986570870056313 | 0.04714165025006878/0.04746642717514078 |
| small | cuda | float16 | 0.5968969139994442 | es | 12.0 | 3/0 | 0.298085935999552/0.30082102160067736 | 0.024840494666629336/0.02506841846672311 |

## Transcripts, observed placement, errors, and per-decode GPU memory

```json
{
  "error": null,
  "cases": [
    {
      "model": "base",
      "requested_device": "cpu",
      "device_index": 0,
      "resolved_model_path": "/app/.cache/huggingface/hub/models--Systran--faster-whisper-base/snapshots/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
      "compute_type": "int8",
      "supported_compute_types": [
        "float32",
        "int16",
        "int8",
        "int8_float32"
      ],
      "load_s": 0.7792835359996388,
      "observed_device": "cpu",
      "observed_compute_type": "int8_float32",
      "error": null,
      "profiles": [
        {
          "language": "en",
          "requested_duration_s": 4.0,
          "runs": [
            {
              "expected_language": "en",
              "repeat": 1,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date.",
              "language": "en",
              "language_probability": 0.9910553693771362,
              "latency_s": 3.1105623690000357,
              "rtf": 0.7776405922500089,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": null,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8752.942170681,
                    "query_end_s": 8752.964299936,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8752.96444268,
                    "query_end_s": 8752.987283032,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8753.087387498,
                    "query_end_s": 8753.116955421,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8753.217086178,
                    "query_end_s": 8753.242252055,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8753.342357402,
                    "query_end_s": 8753.371679882,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8753.471778757,
                    "query_end_s": 8753.495440254,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8753.595550507,
                    "query_end_s": 8753.628114112,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8753.72823645,
                    "query_end_s": 8753.750852699,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8753.850973685,
                    "query_end_s": 8753.876695819,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8753.976832342,
                    "query_end_s": 8754.004296621,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8754.104402038,
                    "query_end_s": 8754.128209667,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8754.228314191,
                    "query_end_s": 8754.256825274,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8754.357752591,
                    "query_end_s": 8754.390090157,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8754.490472842,
                    "query_end_s": 8754.520814919,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8754.624383946,
                    "query_end_s": 8754.64629622,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8754.74639708,
                    "query_end_s": 8754.77703951,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8754.877198754,
                    "query_end_s": 8754.908547157,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8755.008934355,
                    "query_end_s": 8755.035960988,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8755.136053776,
                    "query_end_s": 8755.167648203,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8755.272064342,
                    "query_end_s": 8755.316103081,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8755.416227133,
                    "query_end_s": 8755.440062934,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8755.540169284,
                    "query_end_s": 8755.563981696,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8755.664084599,
                    "query_end_s": 8755.69140886,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8755.791511481,
                    "query_end_s": 8755.815619094,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8755.91572273,
                    "query_end_s": 8755.945234899,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8756.045388289,
                    "query_end_s": 8756.074115512,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8756.075278633,
                    "query_end_s": 8756.098023907,
                    "processes": [],
                    "error": "PID not reported"
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "en",
              "repeat": 2,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date.",
              "language": "en",
              "language_probability": 0.9910553693771362,
              "latency_s": 1.7811701800001174,
              "rtf": 0.44529254500002935,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": null,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8756.098106594,
                    "query_end_s": 8756.120325887,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8756.12044079,
                    "query_end_s": 8756.158868103,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8756.259066909,
                    "query_end_s": 8756.289971247,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8756.390057544,
                    "query_end_s": 8756.416319943,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8756.516417698,
                    "query_end_s": 8756.540622114,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8756.642063415,
                    "query_end_s": 8756.67150773,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8756.771691646,
                    "query_end_s": 8756.796182782,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8756.896293581,
                    "query_end_s": 8756.921177977,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8757.021289631,
                    "query_end_s": 8757.045978807,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8757.146044711,
                    "query_end_s": 8757.168788951,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8757.268919335,
                    "query_end_s": 8757.30764361,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8757.407894424,
                    "query_end_s": 8757.438205908,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8757.539051173,
                    "query_end_s": 8757.587202044,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8757.687310067,
                    "query_end_s": 8757.711933993,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8757.812085879,
                    "query_end_s": 8757.851029676,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8757.901753604,
                    "query_end_s": 8757.924229133,
                    "processes": [],
                    "error": "PID not reported"
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "en",
              "repeat": 3,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date.",
              "language": "en",
              "language_probability": 0.9910553693771362,
              "latency_s": 1.6522415990002628,
              "rtf": 0.4130603997500657,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": null,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8757.924308518,
                    "query_end_s": 8757.945937907,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8757.94605363,
                    "query_end_s": 8757.972150779,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8758.072270263,
                    "query_end_s": 8758.101045377,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8758.201172566,
                    "query_end_s": 8758.23241721,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8758.332554029,
                    "query_end_s": 8758.37139425,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8758.471489549,
                    "query_end_s": 8758.497591554,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8758.599062353,
                    "query_end_s": 8758.639066454,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8758.739182092,
                    "query_end_s": 8758.76472448,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8758.86486185,
                    "query_end_s": 8758.897028799,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8758.998038983,
                    "query_end_s": 8759.027133534,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8759.127274626,
                    "query_end_s": 8759.160114061,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8759.260234053,
                    "query_end_s": 8759.291686255,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8759.391798955,
                    "query_end_s": 8759.421298672,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8759.521411544,
                    "query_end_s": 8759.552204802,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8759.598472627,
                    "query_end_s": 8759.620457938,
                    "processes": [],
                    "error": "PID not reported"
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            }
          ],
          "aggregate": {
            "successes": 3,
            "failures": 0,
            "latency_s_p50": 1.7811701800001174,
            "latency_s_p95": 2.977623150100044,
            "rtf_p50": 0.44529254500002935,
            "rtf_p95": 0.744405787525011
          }
        },
        {
          "language": "en",
          "requested_duration_s": 12.0,
          "runs": [
            {
              "expected_language": "en",
              "repeat": 1,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date and time for tomorrow morning. Thank you for your assistance. Hello, I need help with my appointment. Please confirm the date and time.",
              "language": "en",
              "language_probability": 0.98557448387146,
              "latency_s": 1.9360984949998965,
              "rtf": 0.16134154124999137,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": null,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8759.620551693,
                    "query_end_s": 8759.643652054,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8759.643766588,
                    "query_end_s": 8759.67569757,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8759.775808429,
                    "query_end_s": 8759.802464531,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8759.902614328,
                    "query_end_s": 8759.931749032,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8760.031852424,
                    "query_end_s": 8760.059818566,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8760.159927784,
                    "query_end_s": 8760.196167013,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8760.296283368,
                    "query_end_s": 8760.331049012,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8760.431175019,
                    "query_end_s": 8760.470366164,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8760.571040199,
                    "query_end_s": 8760.604416174,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8760.704540053,
                    "query_end_s": 8760.728166565,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8760.828277862,
                    "query_end_s": 8760.861096242,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8760.961549286,
                    "query_end_s": 8760.991092375,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8761.091202504,
                    "query_end_s": 8761.120134305,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8761.220257176,
                    "query_end_s": 8761.251158088,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8761.351309565,
                    "query_end_s": 8761.382507911,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8761.482664319,
                    "query_end_s": 8761.513265266,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8761.579961831,
                    "query_end_s": 8761.602895864,
                    "processes": [],
                    "error": "PID not reported"
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "en",
              "repeat": 2,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date and time for tomorrow morning. Thank you for your assistance. Hello, I need help with my appointment. Please confirm the date and time.",
              "language": "en",
              "language_probability": 0.98557448387146,
              "latency_s": 2.015140424000492,
              "rtf": 0.16792836866670768,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": null,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8761.60296078,
                    "query_end_s": 8761.626034886,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8761.626145086,
                    "query_end_s": 8761.668066629,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8761.768188427,
                    "query_end_s": 8761.80106297,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8761.901218134,
                    "query_end_s": 8761.92445172,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8762.024570382,
                    "query_end_s": 8762.048086203,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8762.148312318,
                    "query_end_s": 8762.179768427,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8762.279999609,
                    "query_end_s": 8762.312472678,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8762.412591832,
                    "query_end_s": 8762.443116966,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8762.54405079,
                    "query_end_s": 8762.574994775,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8762.675439406,
                    "query_end_s": 8762.721422613,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8762.823046829,
                    "query_end_s": 8762.852928879,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8762.953054802,
                    "query_end_s": 8762.978829552,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8763.078958529,
                    "query_end_s": 8763.106727454,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8763.206842703,
                    "query_end_s": 8763.233938285,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8763.334060321,
                    "query_end_s": 8763.37921387,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8763.479381402,
                    "query_end_s": 8763.511224506,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8763.611361226,
                    "query_end_s": 8763.637516238,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8763.641387454,
                    "query_end_s": 8763.660850737,
                    "processes": [],
                    "error": "PID not reported"
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "en",
              "repeat": 3,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date and time for tomorrow morning. Thank you for your assistance. Hello, I need help with my appointment. Please confirm the date and time.",
              "language": "en",
              "language_probability": 0.98557448387146,
              "latency_s": 1.9707181560006575,
              "rtf": 0.16422651300005478,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": null,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8763.6609228,
                    "query_end_s": 8763.681486382,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8763.681586142,
                    "query_end_s": 8763.71315429,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8763.813296198,
                    "query_end_s": 8763.842446845,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8763.942591603,
                    "query_end_s": 8763.971645557,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8764.071759477,
                    "query_end_s": 8764.099186575,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8764.200060807,
                    "query_end_s": 8764.224772706,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8764.32489072,
                    "query_end_s": 8764.352780431,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8764.452917627,
                    "query_end_s": 8764.480741897,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8764.580860188,
                    "query_end_s": 8764.607480858,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8764.707624186,
                    "query_end_s": 8764.737223598,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8764.837632799,
                    "query_end_s": 8764.86594024,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8764.96604616,
                    "query_end_s": 8764.990737266,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8765.091053676,
                    "query_end_s": 8765.117557598,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8765.217687341,
                    "query_end_s": 8765.25173743,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8765.351843626,
                    "query_end_s": 8765.380520821,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8765.480644882,
                    "query_end_s": 8765.533106522,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8765.633878314,
                    "query_end_s": 8765.664267029,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8765.664322088,
                    "query_end_s": 8765.686128076,
                    "processes": [],
                    "error": "PID not reported"
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            }
          ],
          "aggregate": {
            "successes": 3,
            "failures": 0,
            "latency_s_p50": 1.9707181560006575,
            "latency_s_p95": 2.010698197200509,
            "rtf_p50": 0.16422651300005478,
            "rtf_p95": 0.1675581831000424
          }
        },
        {
          "language": "es",
          "requested_duration_s": 4.0,
          "runs": [
            {
              "expected_language": "es",
              "repeat": 1,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "ahora necesito ayunas con mis cita por favor, con fio",
              "language": "es",
              "language_probability": 0.6938889622688293,
              "latency_s": 1.714823496999088,
              "rtf": 0.428705874249772,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": null,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8765.686222969,
                    "query_end_s": 8765.709364451,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8765.709475982,
                    "query_end_s": 8765.74506268,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8765.845190782,
                    "query_end_s": 8765.879311674,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8765.979440337,
                    "query_end_s": 8766.025103621,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8766.125197577,
                    "query_end_s": 8766.151632078,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8766.251746919,
                    "query_end_s": 8766.281355549,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8766.383042925,
                    "query_end_s": 8766.414011495,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8766.514144024,
                    "query_end_s": 8766.543175912,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8766.64330385,
                    "query_end_s": 8766.669159395,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8766.769263928,
                    "query_end_s": 8766.789773046,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8766.889888633,
                    "query_end_s": 8766.914120073,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8767.014222046,
                    "query_end_s": 8767.039202966,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8767.139326064,
                    "query_end_s": 8767.16688236,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8767.266989523,
                    "query_end_s": 8767.292409137,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8767.392531546,
                    "query_end_s": 8767.421749409,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8767.424435067,
                    "query_end_s": 8767.443787386,
                    "processes": [],
                    "error": "PID not reported"
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "es",
              "repeat": 2,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "ahora necesito ayunas con mis cita por favor, con fio",
              "language": "es",
              "language_probability": 0.6938889622688293,
              "latency_s": 1.737559355000485,
              "rtf": 0.43438983875012127,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": null,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8767.443862528,
                    "query_end_s": 8767.464847945,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8767.46496734,
                    "query_end_s": 8767.494155936,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8767.594279518,
                    "query_end_s": 8767.620881576,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8767.720987695,
                    "query_end_s": 8767.750075676,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8767.850187896,
                    "query_end_s": 8767.875202731,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8767.975916136,
                    "query_end_s": 8767.997524192,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8768.097621512,
                    "query_end_s": 8768.123536172,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8768.224122488,
                    "query_end_s": 8768.251696373,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8768.351809516,
                    "query_end_s": 8768.37637863,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8768.476491027,
                    "query_end_s": 8768.505882213,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8768.60703766,
                    "query_end_s": 8768.642808103,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8768.742914539,
                    "query_end_s": 8768.78410687,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8768.884218885,
                    "query_end_s": 8768.921342195,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8769.021568184,
                    "query_end_s": 8769.046037783,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8769.147040005,
                    "query_end_s": 8769.180631995,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8769.204140987,
                    "query_end_s": 8769.231732763,
                    "processes": [],
                    "error": "PID not reported"
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "es",
              "repeat": 3,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "ahora necesito ayunas con mis cita por favor, con fio",
              "language": "es",
              "language_probability": 0.6938889622688293,
              "latency_s": 1.673675574000299,
              "rtf": 0.4184188935000748,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": null,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8769.231820605,
                    "query_end_s": 8769.25987953,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8769.260027656,
                    "query_end_s": 8769.312266796,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8769.412377895,
                    "query_end_s": 8769.439105343,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8769.539205095,
                    "query_end_s": 8769.564078477,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8769.665095501,
                    "query_end_s": 8769.691011437,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8769.791133092,
                    "query_end_s": 8769.821164902,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8769.922082068,
                    "query_end_s": 8769.948464929,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8770.048564561,
                    "query_end_s": 8770.077215018,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8770.177324464,
                    "query_end_s": 8770.212100114,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8770.312207028,
                    "query_end_s": 8770.336878889,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8770.437015129,
                    "query_end_s": 8770.467248787,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8770.567375799,
                    "query_end_s": 8770.597056247,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8770.697152211,
                    "query_end_s": 8770.720309389,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8770.820436838,
                    "query_end_s": 8770.84767182,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8770.933847799,
                    "query_end_s": 8770.954793581,
                    "processes": [],
                    "error": "PID not reported"
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            }
          ],
          "aggregate": {
            "successes": 3,
            "failures": 0,
            "latency_s_p50": 1.714823496999088,
            "latency_s_p95": 1.7352857692003454,
            "rtf_p50": 0.428705874249772,
            "rtf_p95": 0.43382144230008635
          }
        },
        {
          "language": "es",
          "requested_duration_s": 12.0,
          "runs": [
            {
              "expected_language": "es",
              "repeat": 1,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Ahora, necesito ayuna con mi cita. Por favor, conf\u00edme la fecha y la hora para ma\u00f1ana por la ma\u00f1ana. Muchas gracias por su ayuna. Ahora, necesito ayuna con mi cita.",
              "language": "es",
              "language_probability": 0.8951356410980225,
              "latency_s": 2.063730609999766,
              "rtf": 0.1719775508333138,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": null,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8770.954909497,
                    "query_end_s": 8770.976047243,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8770.976150537,
                    "query_end_s": 8771.000248056,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8771.100351172,
                    "query_end_s": 8771.132119211,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8771.232225284,
                    "query_end_s": 8771.278120134,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8771.378251695,
                    "query_end_s": 8771.40856573,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8771.508702693,
                    "query_end_s": 8771.535306893,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8771.636072488,
                    "query_end_s": 8771.662821048,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8771.762930288,
                    "query_end_s": 8771.79152168,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8771.89162826,
                    "query_end_s": 8771.927306296,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8772.027411129,
                    "query_end_s": 8772.05779609,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8772.157922226,
                    "query_end_s": 8772.179741042,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8772.27985018,
                    "query_end_s": 8772.304564492,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8772.404697265,
                    "query_end_s": 8772.429498537,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8772.530045139,
                    "query_end_s": 8772.560801131,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8772.660915519,
                    "query_end_s": 8772.687747009,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8772.78787179,
                    "query_end_s": 8772.819172566,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8772.919316713,
                    "query_end_s": 8772.947066603,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8773.039998045,
                    "query_end_s": 8773.059545742,
                    "processes": [],
                    "error": "PID not reported"
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "es",
              "repeat": 2,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Ahora, necesito ayuna con mi cita. Por favor, conf\u00edme la fecha y la hora para ma\u00f1ana por la ma\u00f1ana. Muchas gracias por su ayuna. Ahora, necesito ayuna con mi cita.",
              "language": "es",
              "language_probability": 0.8951356410980225,
              "latency_s": 1.9632756890005112,
              "rtf": 0.16360630741670926,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": null,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8773.05962757,
                    "query_end_s": 8773.079686926,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8773.079807678,
                    "query_end_s": 8773.1111776,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8773.211282553,
                    "query_end_s": 8773.242401595,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8773.342495793,
                    "query_end_s": 8773.367105227,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8773.46719567,
                    "query_end_s": 8773.492580943,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8773.592683432,
                    "query_end_s": 8773.61786381,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8773.717995185,
                    "query_end_s": 8773.742381376,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8773.842511364,
                    "query_end_s": 8773.871077471,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8773.972047558,
                    "query_end_s": 8773.999217521,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8774.099330776,
                    "query_end_s": 8774.12629917,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8774.226404496,
                    "query_end_s": 8774.253794206,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8774.353925969,
                    "query_end_s": 8774.378993702,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8774.479143886,
                    "query_end_s": 8774.509089532,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8774.610044714,
                    "query_end_s": 8774.643147036,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8774.743773516,
                    "query_end_s": 8774.779346732,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8774.87948055,
                    "query_end_s": 8774.919722313,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8775.019852447,
                    "query_end_s": 8775.057274281,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8775.05734501,
                    "query_end_s": 8775.081325102,
                    "processes": [],
                    "error": "PID not reported"
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "es",
              "repeat": 3,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Ahora, necesito ayuna con mi cita. Por favor, conf\u00edme la fecha y la hora para ma\u00f1ana por la ma\u00f1ana. Muchas gracias por su ayuna. Ahora, necesito ayuna con mi cita.",
              "language": "es",
              "language_probability": 0.8951356410980225,
              "latency_s": 2.051950431001387,
              "rtf": 0.1709958692501156,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": null,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8775.081390109,
                    "query_end_s": 8775.103330993,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8775.103436952,
                    "query_end_s": 8775.129132141,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8775.233050829,
                    "query_end_s": 8775.277188759,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8775.377292939,
                    "query_end_s": 8775.405492123,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8775.505590351,
                    "query_end_s": 8775.534181039,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8775.635049948,
                    "query_end_s": 8775.66019951,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8775.760294879,
                    "query_end_s": 8775.786936231,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8775.887043256,
                    "query_end_s": 8775.940089388,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8776.040194972,
                    "query_end_s": 8776.064814874,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8776.165060422,
                    "query_end_s": 8776.191935468,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8776.292161733,
                    "query_end_s": 8776.32035014,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8776.420476182,
                    "query_end_s": 8776.44493673,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8776.545072228,
                    "query_end_s": 8776.573349055,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8776.673482187,
                    "query_end_s": 8776.701784014,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8776.802078686,
                    "query_end_s": 8776.831243302,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8776.93191071,
                    "query_end_s": 8776.964627744,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8777.06477087,
                    "query_end_s": 8777.096307108,
                    "processes": [],
                    "error": "PID not reported"
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8777.155535073,
                    "query_end_s": 8777.174396921,
                    "processes": [],
                    "error": "PID not reported"
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            }
          ],
          "aggregate": {
            "successes": 3,
            "failures": 0,
            "latency_s_p50": 2.051950431001387,
            "latency_s_p95": 2.062552592099928,
            "rtf_p50": 0.1709958692501156,
            "rtf_p95": 0.171879382674994
          }
        }
      ],
      "ok": true
    },
    {
      "model": "base",
      "requested_device": "cuda",
      "device_index": 0,
      "resolved_model_path": "/app/.cache/huggingface/hub/models--Systran--faster-whisper-base/snapshots/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
      "compute_type": "float16",
      "supported_compute_types": [
        "float16",
        "float32",
        "int8",
        "int8_float16",
        "int8_float32"
      ],
      "load_s": 0.4242098340000666,
      "observed_device": "cuda",
      "observed_compute_type": "float16",
      "error": null,
      "profiles": [
        {
          "language": "en",
          "requested_duration_s": 4.0,
          "runs": [
            {
              "expected_language": "en",
              "repeat": 1,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date.",
              "language": "en",
              "language_probability": 0.98779296875,
              "latency_s": 3.666939602000639,
              "rtf": 0.9167349005001597,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 394.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8777.644187812,
                    "query_end_s": 8777.66540702,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 316.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8777.665539147,
                    "query_end_s": 8777.700298777,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 348.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8777.800401732,
                    "query_end_s": 8777.826094739,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 350.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8777.926198375,
                    "query_end_s": 8777.946941659,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 350.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8778.04704242,
                    "query_end_s": 8778.070572761,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 350.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8778.170669898,
                    "query_end_s": 8778.189400414,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 350.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8778.289533864,
                    "query_end_s": 8778.325687781,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 360.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8778.425833734,
                    "query_end_s": 8778.447236418,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 360.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8778.547362995,
                    "query_end_s": 8778.572582819,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 360.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8778.672744323,
                    "query_end_s": 8778.693228693,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 360.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8778.793351147,
                    "query_end_s": 8778.815587145,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 360.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8778.915688987,
                    "query_end_s": 8778.937351853,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 360.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8779.037443759,
                    "query_end_s": 8779.056393935,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 360.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8779.15649296,
                    "query_end_s": 8779.175016555,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 362.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8779.275146295,
                    "query_end_s": 8779.298346314,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 362.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8779.398481547,
                    "query_end_s": 8779.421857328,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 362.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8779.522026423,
                    "query_end_s": 8779.547501794,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 362.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8779.64764701,
                    "query_end_s": 8779.670639309,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 362.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8779.770747572,
                    "query_end_s": 8779.791980156,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8779.892070724,
                    "query_end_s": 8779.914717135,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 330.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8780.014820894,
                    "query_end_s": 8780.037926302,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 330.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8780.138065833,
                    "query_end_s": 8780.161540012,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 330.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8780.261644111,
                    "query_end_s": 8780.282046231,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 330.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8780.382184263,
                    "query_end_s": 8780.405458391,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 330.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8780.505558495,
                    "query_end_s": 8780.526521718,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 330.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8780.626628643,
                    "query_end_s": 8780.646129184,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 330.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8780.746246091,
                    "query_end_s": 8780.7701922,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8780.870295203,
                    "query_end_s": 8780.891646603,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8780.991788134,
                    "query_end_s": 8781.015024337,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8781.115141652,
                    "query_end_s": 8781.136565192,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8781.236702801,
                    "query_end_s": 8781.258950692,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8781.332609071,
                    "query_end_s": 8781.354643735,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "en",
              "repeat": 2,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date.",
              "language": "en",
              "language_probability": 0.98779296875,
              "latency_s": 0.0988316129987652,
              "rtf": 0.0247079032496913,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": null,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8781.354739927,
                    "query_end_s": 8781.375496594,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8781.375593012,
                    "query_end_s": 8781.42610732,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8781.475042337,
                    "query_end_s": 8781.494460794,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "en",
              "repeat": 3,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date.",
              "language": "en",
              "language_probability": 0.98779296875,
              "latency_s": 0.08997946699855675,
              "rtf": 0.022494866749639186,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": null,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8781.494521857,
                    "query_end_s": 8781.513142239,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8781.51323074,
                    "query_end_s": 8781.540152807,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 458.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8781.603323723,
                    "query_end_s": 8781.623878413,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            }
          ],
          "aggregate": {
            "successes": 3,
            "failures": 0,
            "latency_s_p50": 0.0988316129987652,
            "latency_s_p95": 3.310128803100451,
            "rtf_p50": 0.0247079032496913,
            "rtf_p95": 0.8275322007751128
          }
        },
        {
          "language": "en",
          "requested_duration_s": 12.0,
          "runs": [
            {
              "expected_language": "en",
              "repeat": 1,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date and time for tomorrow morning. Thank you for your assistance. Hello, I need help with my appointment. Please confirm the date and time.",
              "language": "en",
              "language_probability": 0.9794921875,
              "latency_s": 0.1490749139993568,
              "rtf": 0.0124229094999464,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": null,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8781.623970889,
                    "query_end_s": 8781.642784337,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8781.64288547,
                    "query_end_s": 8781.676089974,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 458.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8781.776183874,
                    "query_end_s": 8781.796089979,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8781.796143806,
                    "query_end_s": 8781.815903499,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "en",
              "repeat": 2,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date and time for tomorrow morning. Thank you for your assistance. Hello, I need help with my appointment. Please confirm the date and time.",
              "language": "en",
              "language_probability": 0.9794921875,
              "latency_s": 0.16889223599901015,
              "rtf": 0.014074352999917513,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 426.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8781.815967609,
                    "query_end_s": 8781.835178789,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8781.835316896,
                    "query_end_s": 8781.865363919,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8781.965469357,
                    "query_end_s": 8781.986768375,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 426.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8782.004330434,
                    "query_end_s": 8782.025316584,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "en",
              "repeat": 3,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date and time for tomorrow morning. Thank you for your assistance. Hello, I need help with my appointment. Please confirm the date and time.",
              "language": "en",
              "language_probability": 0.9794921875,
              "latency_s": 0.1623638810015109,
              "rtf": 0.013530323416792575,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 426.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8782.025380457,
                    "query_end_s": 8782.044337152,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8782.044456138,
                    "query_end_s": 8782.073061574,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 458.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8782.173151004,
                    "query_end_s": 8782.193099562,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 426.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8782.206949561,
                    "query_end_s": 8782.227594095,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            }
          ],
          "aggregate": {
            "successes": 3,
            "failures": 0,
            "latency_s_p50": 0.1623638810015109,
            "latency_s_p95": 0.16823940049926023,
            "rtf_p50": 0.013530323416792575,
            "rtf_p95": 0.01401995004160502
          }
        },
        {
          "language": "es",
          "requested_duration_s": 4.0,
          "runs": [
            {
              "expected_language": "es",
              "repeat": 1,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "ahora necesito ayunas con mis cita por favor, con fio",
              "language": "es",
              "language_probability": 0.74658203125,
              "latency_s": 0.13741028399999777,
              "rtf": 0.03435257099999944,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": null,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8782.227682215,
                    "query_end_s": 8782.249517413,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8782.249659505,
                    "query_end_s": 8782.295481276,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 458.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8782.387220163,
                    "query_end_s": 8782.412146155,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "es",
              "repeat": 2,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "ahora necesito ayunas con mis cita por favor, con fio",
              "language": "es",
              "language_probability": 0.74658203125,
              "latency_s": 0.15309648900074535,
              "rtf": 0.03827412225018634,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": null,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8782.412257739,
                    "query_end_s": 8782.43336132,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8782.433473857,
                    "query_end_s": 8782.463079778,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 458.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8782.563179197,
                    "query_end_s": 8782.592144776,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 426.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8782.592408897,
                    "query_end_s": 8782.61305951,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "es",
              "repeat": 3,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "ahora necesito ayunas con mis cita por favor, con fio",
              "language": "es",
              "language_probability": 0.74658203125,
              "latency_s": 0.09713557499890157,
              "rtf": 0.024283893749725394,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": null,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8782.613139823,
                    "query_end_s": 8782.633346314,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8782.633450549,
                    "query_end_s": 8782.658193303,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 458.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8782.730696945,
                    "query_end_s": 8782.75003793,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            }
          ],
          "aggregate": {
            "successes": 3,
            "failures": 0,
            "latency_s_p50": 0.13741028399999777,
            "latency_s_p95": 0.1515278685006706,
            "rtf_p50": 0.03435257099999944,
            "rtf_p95": 0.03788196712516765
          }
        },
        {
          "language": "es",
          "requested_duration_s": 12.0,
          "runs": [
            {
              "expected_language": "es",
              "repeat": 1,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Ahora, necesito ayuna con mi cita. Por favor, conf\u00edme la fecha y la hora para ma\u00f1ana por la ma\u00f1ana. Muchas gracias por su ayuna. Ahora, necesito ayuna con mi cita.",
              "language": "es",
              "language_probability": 0.88720703125,
              "latency_s": 0.14070960899880447,
              "rtf": 0.011725800749900372,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": null,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8782.750121903,
                    "query_end_s": 8782.772231914,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8782.772345727,
                    "query_end_s": 8782.815100568,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 458.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8782.913175813,
                    "query_end_s": 8782.932680448,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "es",
              "repeat": 2,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Ahora, necesito ayuna con mi cita. Por favor, conf\u00edme la fecha y la hora para ma\u00f1ana por la ma\u00f1ana. Muchas gracias por su ayuna. Ahora, necesito ayuna con mi cita.",
              "language": "es",
              "language_probability": 0.88720703125,
              "latency_s": 0.15648552399943583,
              "rtf": 0.013040460333286319,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 426.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8782.93273974,
                    "query_end_s": 8782.952274693,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8782.952367079,
                    "query_end_s": 8782.97968287,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 458.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8783.079786059,
                    "query_end_s": 8783.100674772,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 426.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8783.10898509,
                    "query_end_s": 8783.129491802,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "es",
              "repeat": 3,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Ahora, necesito ayuna con mi cita. Por favor, conf\u00edme la fecha y la hora para ma\u00f1ana por la ma\u00f1ana. Muchas gracias por su ayuna. Ahora, necesito ayuna con mi cita.",
              "language": "es",
              "language_probability": 0.88720703125,
              "latency_s": 0.15689235300123983,
              "rtf": 0.013074362750103319,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 426.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8783.129571484,
                    "query_end_s": 8783.148478727,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8783.148571372,
                    "query_end_s": 8783.177062317,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 458.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8783.277149599,
                    "query_end_s": 8783.297774277,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 426.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8783.3056872,
                    "query_end_s": 8783.325675083,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 394.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            }
          ],
          "aggregate": {
            "successes": 3,
            "failures": 0,
            "latency_s_p50": 0.15648552399943583,
            "latency_s_p95": 0.15685167010105944,
            "rtf_p50": 0.013040460333286319,
            "rtf_p95": 0.01307097250842162
          }
        }
      ],
      "ok": true
    },
    {
      "model": "small",
      "requested_device": "cpu",
      "device_index": 0,
      "resolved_model_path": "/app/.cache/huggingface/hub/models--Systran--faster-whisper-small/snapshots/536b0662742c02347bc0e980a01041f333bce120",
      "compute_type": "int8",
      "supported_compute_types": [
        "float32",
        "int16",
        "int8",
        "int8_float32"
      ],
      "load_s": 10.253449243999057,
      "observed_device": "cpu",
      "observed_compute_type": "int8_float32",
      "error": null,
      "profiles": [
        {
          "language": "en",
          "requested_duration_s": 4.0,
          "runs": [
            {
              "expected_language": "en",
              "repeat": 1,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date and...",
              "language": "en",
              "language_probability": 0.9675873517990112,
              "latency_s": 5.3852348959990195,
              "rtf": 1.3463087239997549,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 160.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8793.615973282,
                    "query_end_s": 8793.635826401,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8793.635939041,
                    "query_end_s": 8793.682197118,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8793.782295894,
                    "query_end_s": 8793.807577777,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8793.908037745,
                    "query_end_s": 8793.934903122,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8794.035039034,
                    "query_end_s": 8794.062078865,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8794.162177083,
                    "query_end_s": 8794.183158861,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8794.283251439,
                    "query_end_s": 8794.305601174,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8794.405729782,
                    "query_end_s": 8794.430660889,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8794.530826891,
                    "query_end_s": 8794.553748253,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8794.653849146,
                    "query_end_s": 8794.674461087,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8794.774566677,
                    "query_end_s": 8794.797842968,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8794.897989709,
                    "query_end_s": 8794.925168998,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8795.026040272,
                    "query_end_s": 8795.05012047,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8795.151599939,
                    "query_end_s": 8795.183189576,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8795.283362139,
                    "query_end_s": 8795.314047879,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8795.414154861,
                    "query_end_s": 8795.437059981,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8795.537171426,
                    "query_end_s": 8795.570398461,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8795.670511085,
                    "query_end_s": 8795.692409944,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8795.79252777,
                    "query_end_s": 8795.816695377,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8795.91681964,
                    "query_end_s": 8795.940190372,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8796.040302019,
                    "query_end_s": 8796.069121709,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8796.169228341,
                    "query_end_s": 8796.192351871,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8796.293041214,
                    "query_end_s": 8796.316511521,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8796.416639584,
                    "query_end_s": 8796.44597606,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8796.546047015,
                    "query_end_s": 8796.566988928,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8796.667117898,
                    "query_end_s": 8796.692556771,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8796.792709659,
                    "query_end_s": 8796.818789557,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8796.918893553,
                    "query_end_s": 8796.943829603,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8797.043977918,
                    "query_end_s": 8797.080778947,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8797.181058447,
                    "query_end_s": 8797.217546377,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8797.318227039,
                    "query_end_s": 8797.339935582,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8797.440052696,
                    "query_end_s": 8797.465179898,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8797.565310253,
                    "query_end_s": 8797.598298076,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8797.698410328,
                    "query_end_s": 8797.721109378,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8797.822041821,
                    "query_end_s": 8797.847954174,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8797.948044936,
                    "query_end_s": 8797.975539111,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8798.075643564,
                    "query_end_s": 8798.100699212,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8798.200806867,
                    "query_end_s": 8798.226498789,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8798.326619748,
                    "query_end_s": 8798.354401706,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8798.454514415,
                    "query_end_s": 8798.478107388,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8798.578208774,
                    "query_end_s": 8798.599540751,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8798.70006695,
                    "query_end_s": 8798.726859304,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8798.827070271,
                    "query_end_s": 8798.856945723,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8798.957116926,
                    "query_end_s": 8798.990102827,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8799.021298432,
                    "query_end_s": 8799.040239557,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "en",
              "repeat": 2,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date and...",
              "language": "en",
              "language_probability": 0.9675873517990112,
              "latency_s": 5.652498782999828,
              "rtf": 1.413124695749957,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 160.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8799.040334746,
                    "query_end_s": 8799.058685731,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8799.058774124,
                    "query_end_s": 8799.08851357,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8799.191048541,
                    "query_end_s": 8799.22647321,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8799.326590461,
                    "query_end_s": 8799.359074145,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8799.459191456,
                    "query_end_s": 8799.48312467,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8799.583233199,
                    "query_end_s": 8799.606433396,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8799.706529613,
                    "query_end_s": 8799.730412035,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8799.830531138,
                    "query_end_s": 8799.856289727,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8799.956388837,
                    "query_end_s": 8799.979644298,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8800.08006644,
                    "query_end_s": 8800.108078229,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8800.211037859,
                    "query_end_s": 8800.247375929,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8800.347486831,
                    "query_end_s": 8800.369846177,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8800.46994745,
                    "query_end_s": 8800.504949681,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8800.605058405,
                    "query_end_s": 8800.633420141,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8800.733528303,
                    "query_end_s": 8800.764268624,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8800.865040877,
                    "query_end_s": 8800.892320391,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8800.992432094,
                    "query_end_s": 8801.022226998,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8801.122326105,
                    "query_end_s": 8801.147549129,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8801.247651192,
                    "query_end_s": 8801.272016526,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8801.372461279,
                    "query_end_s": 8801.397491077,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8801.497602636,
                    "query_end_s": 8801.520189145,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8801.620304274,
                    "query_end_s": 8801.646081058,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8801.746195295,
                    "query_end_s": 8801.774126008,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8801.875214287,
                    "query_end_s": 8801.904180565,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8802.004318275,
                    "query_end_s": 8802.03399066,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8802.134126989,
                    "query_end_s": 8802.162796935,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8802.262908337,
                    "query_end_s": 8802.28312932,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8802.383382528,
                    "query_end_s": 8802.4125684,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8802.512696831,
                    "query_end_s": 8802.5340733,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8802.635051164,
                    "query_end_s": 8802.670962616,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8802.771044673,
                    "query_end_s": 8802.806600155,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8802.906699562,
                    "query_end_s": 8802.93311939,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8803.033229896,
                    "query_end_s": 8803.060155716,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8803.160248163,
                    "query_end_s": 8803.18018842,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8803.280297425,
                    "query_end_s": 8803.306162569,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8803.406282407,
                    "query_end_s": 8803.430206286,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8803.530321593,
                    "query_end_s": 8803.55906581,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8803.659540282,
                    "query_end_s": 8803.688123717,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8803.788304441,
                    "query_end_s": 8803.815196005,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8803.915367005,
                    "query_end_s": 8803.936271296,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8804.036391194,
                    "query_end_s": 8804.063374272,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8804.163473591,
                    "query_end_s": 8804.187702165,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8804.287973462,
                    "query_end_s": 8804.313546298,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8804.413677839,
                    "query_end_s": 8804.445833391,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8804.545970655,
                    "query_end_s": 8804.582561495,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8804.682681251,
                    "query_end_s": 8804.711436169,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8804.711471706,
                    "query_end_s": 8804.731939473,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "en",
              "repeat": 3,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date and...",
              "language": "en",
              "language_probability": 0.9675873517990112,
              "latency_s": 6.039673876000961,
              "rtf": 1.5099184690002403,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 160.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8804.732069729,
                    "query_end_s": 8804.751347331,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8804.751441228,
                    "query_end_s": 8804.782086928,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8804.88218709,
                    "query_end_s": 8804.910346852,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8805.010451635,
                    "query_end_s": 8805.050710318,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8805.151047475,
                    "query_end_s": 8805.190120737,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8805.290245332,
                    "query_end_s": 8805.316995459,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8805.418042499,
                    "query_end_s": 8805.444152933,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8805.544258752,
                    "query_end_s": 8805.56652856,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8805.666672185,
                    "query_end_s": 8805.696165943,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8805.796274506,
                    "query_end_s": 8805.823808425,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8805.923921975,
                    "query_end_s": 8805.951112702,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8806.05504652,
                    "query_end_s": 8806.105149981,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8806.205252892,
                    "query_end_s": 8806.237123197,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8806.338052103,
                    "query_end_s": 8806.375329063,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8806.475451708,
                    "query_end_s": 8806.503686859,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8806.603800384,
                    "query_end_s": 8806.625295693,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8806.725396753,
                    "query_end_s": 8806.747464629,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8806.847601435,
                    "query_end_s": 8806.878155342,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8806.978263114,
                    "query_end_s": 8807.011198949,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8807.111314151,
                    "query_end_s": 8807.136027475,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8807.236209366,
                    "query_end_s": 8807.267180532,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8807.367285252,
                    "query_end_s": 8807.396470523,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8807.499120084,
                    "query_end_s": 8807.537478158,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8807.637605996,
                    "query_end_s": 8807.669275678,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8807.769437987,
                    "query_end_s": 8807.797279478,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8807.897420732,
                    "query_end_s": 8807.924111228,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8808.024496494,
                    "query_end_s": 8808.054171632,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8808.154277518,
                    "query_end_s": 8808.179970627,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8808.280049513,
                    "query_end_s": 8808.305820409,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8808.405923091,
                    "query_end_s": 8808.433670283,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8808.533774501,
                    "query_end_s": 8808.574041747,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8808.675544695,
                    "query_end_s": 8808.707743158,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8808.807843329,
                    "query_end_s": 8808.857144945,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8808.957244902,
                    "query_end_s": 8808.996855876,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8809.096963311,
                    "query_end_s": 8809.142906247,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8809.243043577,
                    "query_end_s": 8809.282234773,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8809.382393594,
                    "query_end_s": 8809.421396268,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8809.521499349,
                    "query_end_s": 8809.561126992,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8809.661243446,
                    "query_end_s": 8809.694782188,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8809.796052433,
                    "query_end_s": 8809.833285413,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8809.933390994,
                    "query_end_s": 8809.958012995,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8810.05815888,
                    "query_end_s": 8810.095574153,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8810.195678025,
                    "query_end_s": 8810.238999427,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8810.339110509,
                    "query_end_s": 8810.375152444,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8810.475361536,
                    "query_end_s": 8810.513332478,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8810.613503581,
                    "query_end_s": 8810.649346816,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8810.749466301,
                    "query_end_s": 8810.794850088,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8810.794904554,
                    "query_end_s": 8810.817799048,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            }
          ],
          "aggregate": {
            "successes": 3,
            "failures": 0,
            "latency_s_p50": 5.652498782999828,
            "latency_s_p95": 6.000956366700848,
            "rtf_p50": 1.413124695749957,
            "rtf_p95": 1.500239091675212
          }
        },
        {
          "language": "en",
          "requested_duration_s": 12.0,
          "runs": [
            {
              "expected_language": "en",
              "repeat": 1,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date and time for tomorrow morning. Thank you for your assistance. Hello, I need help with my appointment. Please confirm the date and time for tomorrow morning.",
              "language": "en",
              "language_probability": 0.9709972143173218,
              "latency_s": 6.305368167999404,
              "rtf": 0.5254473473332837,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 160.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8810.817912673,
                    "query_end_s": 8810.840996364,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8810.841140947,
                    "query_end_s": 8810.88748618,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8810.987598814,
                    "query_end_s": 8811.014080823,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8811.114185294,
                    "query_end_s": 8811.138577512,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8811.238690192,
                    "query_end_s": 8811.269086932,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8811.370043323,
                    "query_end_s": 8811.403561151,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8811.503666612,
                    "query_end_s": 8811.530692302,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8811.630822281,
                    "query_end_s": 8811.6582484,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8811.758351738,
                    "query_end_s": 8811.792889695,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8811.892996088,
                    "query_end_s": 8811.917839994,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8812.01794534,
                    "query_end_s": 8812.047201525,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8812.14731669,
                    "query_end_s": 8812.177146748,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8812.278043424,
                    "query_end_s": 8812.307677631,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8812.407797312,
                    "query_end_s": 8812.4393497,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8812.539500976,
                    "query_end_s": 8812.595354538,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8812.695457448,
                    "query_end_s": 8812.733295316,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8812.834041921,
                    "query_end_s": 8812.868151724,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8812.968264388,
                    "query_end_s": 8812.99406448,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8813.094169393,
                    "query_end_s": 8813.123392682,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8813.223499019,
                    "query_end_s": 8813.253936397,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8813.354048034,
                    "query_end_s": 8813.380967119,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8813.481056186,
                    "query_end_s": 8813.506462181,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8813.606577356,
                    "query_end_s": 8813.630532064,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8813.730645591,
                    "query_end_s": 8813.757107385,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8813.857219634,
                    "query_end_s": 8813.885022627,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8813.985142115,
                    "query_end_s": 8814.015872269,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8814.116049205,
                    "query_end_s": 8814.141802855,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8814.241911247,
                    "query_end_s": 8814.267321153,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8814.367963437,
                    "query_end_s": 8814.398638098,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8814.498730772,
                    "query_end_s": 8814.525289986,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8814.625387747,
                    "query_end_s": 8814.650195491,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8814.750298692,
                    "query_end_s": 8814.777591129,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8814.877715154,
                    "query_end_s": 8814.908448638,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8815.008551544,
                    "query_end_s": 8815.034153211,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8815.134378316,
                    "query_end_s": 8815.17763049,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8815.278059246,
                    "query_end_s": 8815.309170955,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8815.409978673,
                    "query_end_s": 8815.43742927,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8815.537538805,
                    "query_end_s": 8815.563772086,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8815.663875426,
                    "query_end_s": 8815.694361502,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8815.79487283,
                    "query_end_s": 8815.81845488,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8815.918547698,
                    "query_end_s": 8815.943232833,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8816.043380508,
                    "query_end_s": 8816.072319629,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8816.172441102,
                    "query_end_s": 8816.201096147,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8816.30122482,
                    "query_end_s": 8816.343529238,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8816.443648253,
                    "query_end_s": 8816.487913676,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8816.588063663,
                    "query_end_s": 8816.61839952,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8816.718520124,
                    "query_end_s": 8816.75367433,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8816.853830404,
                    "query_end_s": 8816.889973607,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8816.991061327,
                    "query_end_s": 8817.025209403,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8817.125336685,
                    "query_end_s": 8817.163420341,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8817.163473886,
                    "query_end_s": 8817.186432352,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "en",
              "repeat": 2,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date and time for tomorrow morning. Thank you for your assistance. Hello, I need help with my appointment. Please confirm the date and time for tomorrow morning.",
              "language": "en",
              "language_probability": 0.9709972143173218,
              "latency_s": 6.253081712000494,
              "rtf": 0.5210901426667078,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 160.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8817.18653311,
                    "query_end_s": 8817.210165841,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8817.210269802,
                    "query_end_s": 8817.262121939,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8817.362235424,
                    "query_end_s": 8817.39385708,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8817.493976164,
                    "query_end_s": 8817.545122071,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8817.645233781,
                    "query_end_s": 8817.675243225,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8817.7772761,
                    "query_end_s": 8817.81353981,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8817.913741463,
                    "query_end_s": 8817.942106984,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8818.04221459,
                    "query_end_s": 8818.066383669,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8818.16651917,
                    "query_end_s": 8818.197529863,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8818.297647375,
                    "query_end_s": 8818.332124634,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8818.432236151,
                    "query_end_s": 8818.458320332,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8818.558422696,
                    "query_end_s": 8818.586142913,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8818.686275837,
                    "query_end_s": 8818.714273515,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8818.814382013,
                    "query_end_s": 8818.851105313,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8818.951200175,
                    "query_end_s": 8818.979732591,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8819.079853626,
                    "query_end_s": 8819.107228503,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8819.207369924,
                    "query_end_s": 8819.237385,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8819.337507386,
                    "query_end_s": 8819.3624388,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8819.463075757,
                    "query_end_s": 8819.498272428,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8819.59841754,
                    "query_end_s": 8819.630327138,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8819.730433153,
                    "query_end_s": 8819.761122701,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8819.861237209,
                    "query_end_s": 8819.895654973,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8819.996039342,
                    "query_end_s": 8820.035193912,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8820.135714864,
                    "query_end_s": 8820.170178892,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8820.270580033,
                    "query_end_s": 8820.301582547,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8820.401699011,
                    "query_end_s": 8820.431128717,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8820.532034598,
                    "query_end_s": 8820.559972225,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8820.660073634,
                    "query_end_s": 8820.690288251,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8820.790388498,
                    "query_end_s": 8820.816042484,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8820.916140549,
                    "query_end_s": 8820.957231647,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8821.057349445,
                    "query_end_s": 8821.08627786,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8821.18638761,
                    "query_end_s": 8821.211952983,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8821.312037161,
                    "query_end_s": 8821.343303919,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8821.443410526,
                    "query_end_s": 8821.488244719,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8821.588363519,
                    "query_end_s": 8821.611924732,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8821.712052615,
                    "query_end_s": 8821.737343996,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8821.837445483,
                    "query_end_s": 8821.865044596,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8821.965156865,
                    "query_end_s": 8821.9953643,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8822.095458022,
                    "query_end_s": 8822.120924289,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8822.221043358,
                    "query_end_s": 8822.245494177,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8822.345594552,
                    "query_end_s": 8822.379664773,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8822.47976479,
                    "query_end_s": 8822.506190226,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8822.606302874,
                    "query_end_s": 8822.640874523,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8822.741010899,
                    "query_end_s": 8822.77435747,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8822.875059058,
                    "query_end_s": 8822.916348218,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8823.01651822,
                    "query_end_s": 8823.067437583,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8823.167966264,
                    "query_end_s": 8823.202822901,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8823.302934735,
                    "query_end_s": 8823.339516426,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8823.439700305,
                    "query_end_s": 8823.471512927,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8823.471551375,
                    "query_end_s": 8823.496319546,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "en",
              "repeat": 3,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date and time for tomorrow morning. Thank you for your assistance. Hello, I need help with my appointment. Please confirm the date and time for tomorrow morning.",
              "language": "en",
              "language_probability": 0.9709972143173218,
              "latency_s": 6.256995380999797,
              "rtf": 0.5214162817499831,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 160.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8823.496416134,
                    "query_end_s": 8823.52011183,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8823.520212078,
                    "query_end_s": 8823.548696219,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8823.648795406,
                    "query_end_s": 8823.676077165,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8823.77704689,
                    "query_end_s": 8823.813865657,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8823.913988545,
                    "query_end_s": 8823.946389148,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8824.047034244,
                    "query_end_s": 8824.078183729,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8824.1782841,
                    "query_end_s": 8824.204207421,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8824.304326575,
                    "query_end_s": 8824.333630485,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8824.434112002,
                    "query_end_s": 8824.458073382,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8824.558172379,
                    "query_end_s": 8824.584413838,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8824.684536244,
                    "query_end_s": 8824.709783069,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8824.809890939,
                    "query_end_s": 8824.83285331,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8824.932953744,
                    "query_end_s": 8824.957246782,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8825.057723935,
                    "query_end_s": 8825.094559482,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8825.194675523,
                    "query_end_s": 8825.236460926,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8825.336582769,
                    "query_end_s": 8825.362335106,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8825.462444027,
                    "query_end_s": 8825.486160221,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8825.5862648,
                    "query_end_s": 8825.616494688,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8825.71706795,
                    "query_end_s": 8825.751611534,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8825.85171422,
                    "query_end_s": 8825.885121069,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8825.985230172,
                    "query_end_s": 8826.015094632,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8826.115232712,
                    "query_end_s": 8826.143325742,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8826.243433703,
                    "query_end_s": 8826.267323386,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8826.36799606,
                    "query_end_s": 8826.406265961,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8826.506387069,
                    "query_end_s": 8826.548129538,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8826.649057058,
                    "query_end_s": 8826.672661421,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8826.772763707,
                    "query_end_s": 8826.801048245,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8826.901157253,
                    "query_end_s": 8826.931255674,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8827.031359602,
                    "query_end_s": 8827.06118461,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8827.161290504,
                    "query_end_s": 8827.186204857,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8827.28723966,
                    "query_end_s": 8827.31792667,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8827.418031392,
                    "query_end_s": 8827.446643468,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8827.546746459,
                    "query_end_s": 8827.574282142,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8827.677064613,
                    "query_end_s": 8827.711411414,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8827.811535912,
                    "query_end_s": 8827.84199368,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8827.942124722,
                    "query_end_s": 8827.973999875,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8828.074113901,
                    "query_end_s": 8828.09850488,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8828.198591998,
                    "query_end_s": 8828.22584571,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8828.325956743,
                    "query_end_s": 8828.352714103,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8828.452817071,
                    "query_end_s": 8828.480651126,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8828.581044297,
                    "query_end_s": 8828.612395108,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8828.712500639,
                    "query_end_s": 8828.743062913,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8828.843188617,
                    "query_end_s": 8828.882151438,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8828.982275371,
                    "query_end_s": 8829.016826321,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8829.116958691,
                    "query_end_s": 8829.152322738,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8829.252454495,
                    "query_end_s": 8829.289845502,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8829.389975186,
                    "query_end_s": 8829.424094038,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8829.524193689,
                    "query_end_s": 8829.563197819,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8829.664109275,
                    "query_end_s": 8829.701780744,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8829.77734089,
                    "query_end_s": 8829.802787016,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            }
          ],
          "aggregate": {
            "successes": 3,
            "failures": 0,
            "latency_s_p50": 6.256995380999797,
            "latency_s_p95": 6.300530889299443,
            "rtf_p50": 0.5214162817499831,
            "rtf_p95": 0.5250442407749536
          }
        },
        {
          "language": "es",
          "requested_duration_s": 4.0,
          "runs": [
            {
              "expected_language": "es",
              "repeat": 1,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "Hola, necesito ayuda con mi cita. Por favor, conf\u00ed.",
              "language": "es",
              "language_probability": 0.4890117943286896,
              "latency_s": 5.714701552000406,
              "rtf": 1.4286753880001015,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 160.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8829.802914878,
                    "query_end_s": 8829.826451686,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8829.826552773,
                    "query_end_s": 8829.863107804,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8829.96322333,
                    "query_end_s": 8829.988806558,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8830.089042894,
                    "query_end_s": 8830.131063913,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8830.232047826,
                    "query_end_s": 8830.263872047,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8830.363986674,
                    "query_end_s": 8830.388999431,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8830.489101072,
                    "query_end_s": 8830.511646196,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8830.611789854,
                    "query_end_s": 8830.642139294,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8830.742244567,
                    "query_end_s": 8830.775178983,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8830.876122969,
                    "query_end_s": 8830.91351723,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8831.013652129,
                    "query_end_s": 8831.043450651,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8831.143557153,
                    "query_end_s": 8831.176181042,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8831.276295825,
                    "query_end_s": 8831.304317942,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8831.40443546,
                    "query_end_s": 8831.435934363,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8831.536077567,
                    "query_end_s": 8831.562410193,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8831.663042977,
                    "query_end_s": 8831.691697197,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8831.791806697,
                    "query_end_s": 8831.817167369,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8831.917311002,
                    "query_end_s": 8831.950299679,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8832.050406193,
                    "query_end_s": 8832.07829493,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8832.178409184,
                    "query_end_s": 8832.205751895,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8832.305866492,
                    "query_end_s": 8832.330886803,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8832.431009084,
                    "query_end_s": 8832.458626007,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8832.558754722,
                    "query_end_s": 8832.609849868,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8832.709953946,
                    "query_end_s": 8832.745578134,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8832.845694358,
                    "query_end_s": 8832.884524344,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8832.984649147,
                    "query_end_s": 8833.011707618,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8833.111802776,
                    "query_end_s": 8833.136280699,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8833.237048044,
                    "query_end_s": 8833.270270419,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8833.370375374,
                    "query_end_s": 8833.402114843,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8833.50221857,
                    "query_end_s": 8833.527552531,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8833.62768122,
                    "query_end_s": 8833.655273403,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8833.755428972,
                    "query_end_s": 8833.783745649,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8833.883863636,
                    "query_end_s": 8833.910903204,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8834.01105683,
                    "query_end_s": 8834.04263995,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8834.142772149,
                    "query_end_s": 8834.174076476,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8834.27453861,
                    "query_end_s": 8834.32119458,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8834.421299691,
                    "query_end_s": 8834.458901486,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8834.559030671,
                    "query_end_s": 8834.588950418,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8834.689053515,
                    "query_end_s": 8834.712434682,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8834.812539257,
                    "query_end_s": 8834.83707318,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8834.937183116,
                    "query_end_s": 8834.962284362,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8835.06241866,
                    "query_end_s": 8835.090241813,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8835.191066249,
                    "query_end_s": 8835.220698208,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8835.320803006,
                    "query_end_s": 8835.357903761,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8835.458085621,
                    "query_end_s": 8835.504422007,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8835.541498634,
                    "query_end_s": 8835.5627967,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "es",
              "repeat": 2,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "Hola, necesito ayuda con mi cita. Por favor, conf\u00ed.",
              "language": "es",
              "language_probability": 0.4890117943286896,
              "latency_s": 5.844105341000613,
              "rtf": 1.4610263352501534,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 160.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8835.562896433,
                    "query_end_s": 8835.585268533,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8835.585358041,
                    "query_end_s": 8835.618065746,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8835.719039889,
                    "query_end_s": 8835.747519403,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8835.848054911,
                    "query_end_s": 8835.891403506,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8835.991525058,
                    "query_end_s": 8836.019924244,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8836.120063111,
                    "query_end_s": 8836.144092639,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8836.244188699,
                    "query_end_s": 8836.268750277,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8836.368926484,
                    "query_end_s": 8836.395918473,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8836.49602415,
                    "query_end_s": 8836.520664371,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8836.620778407,
                    "query_end_s": 8836.648669995,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8836.748794315,
                    "query_end_s": 8836.780246003,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8836.880392057,
                    "query_end_s": 8836.906094109,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8837.006191815,
                    "query_end_s": 8837.031331314,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8837.131424197,
                    "query_end_s": 8837.16107631,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8837.263049583,
                    "query_end_s": 8837.296773885,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8837.396890077,
                    "query_end_s": 8837.421185688,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8837.521278991,
                    "query_end_s": 8837.54711836,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8837.647315202,
                    "query_end_s": 8837.674736408,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8837.774860085,
                    "query_end_s": 8837.800838443,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8837.901047617,
                    "query_end_s": 8837.926103328,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8838.026207941,
                    "query_end_s": 8838.066103808,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8838.16621786,
                    "query_end_s": 8838.191378963,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8838.291476476,
                    "query_end_s": 8838.325091706,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8838.425209174,
                    "query_end_s": 8838.453219453,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8838.553317069,
                    "query_end_s": 8838.589745505,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8838.689856999,
                    "query_end_s": 8838.711916319,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8838.81204773,
                    "query_end_s": 8838.843214873,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8838.94334562,
                    "query_end_s": 8838.971636749,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8839.071811553,
                    "query_end_s": 8839.110105421,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8839.212048668,
                    "query_end_s": 8839.24572942,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8839.34584607,
                    "query_end_s": 8839.378343385,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8839.478444184,
                    "query_end_s": 8839.504539359,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8839.604676602,
                    "query_end_s": 8839.632443395,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8839.732532267,
                    "query_end_s": 8839.759165184,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8839.859276783,
                    "query_end_s": 8839.884778591,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8839.984911706,
                    "query_end_s": 8840.033101602,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8840.1332015,
                    "query_end_s": 8840.16217848,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8840.262285676,
                    "query_end_s": 8840.299032161,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8840.399167227,
                    "query_end_s": 8840.428657674,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8840.528748183,
                    "query_end_s": 8840.555234511,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8840.655351268,
                    "query_end_s": 8840.685411816,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8840.785512228,
                    "query_end_s": 8840.811881399,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8840.912027577,
                    "query_end_s": 8840.943770432,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8841.043881098,
                    "query_end_s": 8841.098183686,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8841.198314421,
                    "query_end_s": 8841.228189616,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8841.328299273,
                    "query_end_s": 8841.367182561,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8841.42958407,
                    "query_end_s": 8841.453689816,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "es",
              "repeat": 3,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "Hola, necesito ayuda con mi cita. Por favor, conf\u00ed.",
              "language": "es",
              "language_probability": 0.4890117943286896,
              "latency_s": 5.681963864999489,
              "rtf": 1.4204909662498721,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 160.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8841.453785343,
                    "query_end_s": 8841.476141944,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8841.476242995,
                    "query_end_s": 8841.509074975,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8841.60923315,
                    "query_end_s": 8841.641607765,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8841.741716624,
                    "query_end_s": 8841.769382874,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8841.869511314,
                    "query_end_s": 8841.897278347,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8841.997400946,
                    "query_end_s": 8842.026359824,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8842.126485161,
                    "query_end_s": 8842.151879841,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8842.25210015,
                    "query_end_s": 8842.282114806,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8842.382211214,
                    "query_end_s": 8842.436201551,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8842.536313176,
                    "query_end_s": 8842.56155963,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8842.661667166,
                    "query_end_s": 8842.686748265,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8842.786847778,
                    "query_end_s": 8842.811676179,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8842.911777549,
                    "query_end_s": 8842.936784225,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8843.036896415,
                    "query_end_s": 8843.071947426,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8843.172073778,
                    "query_end_s": 8843.19774343,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8843.297839833,
                    "query_end_s": 8843.322406343,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8843.422678255,
                    "query_end_s": 8843.456315844,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8843.557051875,
                    "query_end_s": 8843.588187212,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8843.688289192,
                    "query_end_s": 8843.712321096,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8843.812416833,
                    "query_end_s": 8843.837850416,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8843.937959273,
                    "query_end_s": 8843.963257692,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8844.066610163,
                    "query_end_s": 8844.104938698,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8844.205053733,
                    "query_end_s": 8844.233859279,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8844.33396812,
                    "query_end_s": 8844.357641127,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8844.457742914,
                    "query_end_s": 8844.48284388,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8844.582952542,
                    "query_end_s": 8844.643279334,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8844.743487819,
                    "query_end_s": 8844.775321156,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8844.876058129,
                    "query_end_s": 8844.909140655,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8845.009320837,
                    "query_end_s": 8845.037886846,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8845.137988187,
                    "query_end_s": 8845.183375467,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8845.283481092,
                    "query_end_s": 8845.321191528,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8845.422057306,
                    "query_end_s": 8845.463127725,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8845.563259629,
                    "query_end_s": 8845.591177323,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8845.691290912,
                    "query_end_s": 8845.722839664,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8845.82293838,
                    "query_end_s": 8845.844757219,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8845.944894833,
                    "query_end_s": 8845.973201217,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8846.074280303,
                    "query_end_s": 8846.09677622,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8846.196874834,
                    "query_end_s": 8846.224362328,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8846.32449726,
                    "query_end_s": 8846.352102652,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8846.452195413,
                    "query_end_s": 8846.483247028,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8846.583343999,
                    "query_end_s": 8846.604701258,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8846.704815226,
                    "query_end_s": 8846.7324119,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8846.83253569,
                    "query_end_s": 8846.864441121,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8846.964576166,
                    "query_end_s": 8846.998209765,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8847.098363875,
                    "query_end_s": 8847.134460514,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8847.158398017,
                    "query_end_s": 8847.183085943,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            }
          ],
          "aggregate": {
            "successes": 3,
            "failures": 0,
            "latency_s_p50": 5.714701552000406,
            "latency_s_p95": 5.831164962100592,
            "rtf_p50": 1.4286753880001015,
            "rtf_p95": 1.457791240525148
          }
        },
        {
          "language": "es",
          "requested_duration_s": 12.0,
          "runs": [
            {
              "expected_language": "es",
              "repeat": 1,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Hola, necesito ayuda con mi tita. Por favor confirme la fecha y la hora para ma\u00f1ana por la ma\u00f1ana. Muchas gracias por su ayuda. Hola, necesito ayuda con mi tita.",
              "language": "es",
              "language_probability": 0.5662669539451599,
              "latency_s": 5.941860671000541,
              "rtf": 0.4951550559167117,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 160.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8847.183254583,
                    "query_end_s": 8847.204813334,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8847.20490807,
                    "query_end_s": 8847.231211931,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8847.331317245,
                    "query_end_s": 8847.356860047,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8847.456958539,
                    "query_end_s": 8847.48332949,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8847.584069604,
                    "query_end_s": 8847.63112469,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8847.731225952,
                    "query_end_s": 8847.762835331,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8847.862939655,
                    "query_end_s": 8847.893423442,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8847.993576468,
                    "query_end_s": 8848.022725083,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8848.122834416,
                    "query_end_s": 8848.147093547,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8848.247256408,
                    "query_end_s": 8848.278021426,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8848.378149269,
                    "query_end_s": 8848.407296909,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8848.507404213,
                    "query_end_s": 8848.535796462,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8848.636041126,
                    "query_end_s": 8848.667127259,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8848.76723445,
                    "query_end_s": 8848.811751173,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8848.911856661,
                    "query_end_s": 8848.938130945,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8849.038230357,
                    "query_end_s": 8849.061029337,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8849.161145335,
                    "query_end_s": 8849.190026572,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8849.291207951,
                    "query_end_s": 8849.322111426,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8849.42221625,
                    "query_end_s": 8849.44477681,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8849.544884667,
                    "query_end_s": 8849.577538398,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8849.677642636,
                    "query_end_s": 8849.702493834,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8849.802640115,
                    "query_end_s": 8849.831984544,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8849.932041447,
                    "query_end_s": 8849.956819136,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8850.056917091,
                    "query_end_s": 8850.08521677,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8850.186052884,
                    "query_end_s": 8850.238201265,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8850.33832053,
                    "query_end_s": 8850.365733188,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8850.465850249,
                    "query_end_s": 8850.492181113,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8850.594062042,
                    "query_end_s": 8850.649522778,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8850.74963758,
                    "query_end_s": 8850.777316152,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8850.877487323,
                    "query_end_s": 8850.907059875,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8851.007273389,
                    "query_end_s": 8851.038199852,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8851.13836121,
                    "query_end_s": 8851.163885097,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8851.264015696,
                    "query_end_s": 8851.291651832,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8851.391756873,
                    "query_end_s": 8851.428252517,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8851.528383979,
                    "query_end_s": 8851.559347231,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8851.659504476,
                    "query_end_s": 8851.683720867,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8851.783824902,
                    "query_end_s": 8851.807522554,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8851.907635537,
                    "query_end_s": 8851.949511503,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8852.049629044,
                    "query_end_s": 8852.075762021,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8852.175880151,
                    "query_end_s": 8852.200472108,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8852.300694782,
                    "query_end_s": 8852.332308885,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8852.432453392,
                    "query_end_s": 8852.471687936,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8852.571998251,
                    "query_end_s": 8852.6415427,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8852.741681403,
                    "query_end_s": 8852.77878511,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8852.878932755,
                    "query_end_s": 8852.912102957,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8853.012240929,
                    "query_end_s": 8853.052094224,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8853.146877184,
                    "query_end_s": 8853.169697676,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "es",
              "repeat": 2,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Hola, necesito ayuda con mi tita. Por favor confirme la fecha y la hora para ma\u00f1ana por la ma\u00f1ana. Muchas gracias por su ayuda. Hola, necesito ayuda con mi tita.",
              "language": "es",
              "language_probability": 0.5662669539451599,
              "latency_s": 6.251168484999653,
              "rtf": 0.5209307070833044,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 160.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8853.169796494,
                    "query_end_s": 8853.19238657,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8853.192483416,
                    "query_end_s": 8853.238196808,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8853.338308075,
                    "query_end_s": 8853.364421817,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8853.464526191,
                    "query_end_s": 8853.490138348,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8853.590246138,
                    "query_end_s": 8853.617924136,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8853.718066463,
                    "query_end_s": 8853.748260077,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8853.848371522,
                    "query_end_s": 8853.880709215,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8853.980818691,
                    "query_end_s": 8854.014209825,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8854.116083295,
                    "query_end_s": 8854.151674037,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8854.251783387,
                    "query_end_s": 8854.28595414,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8854.386044445,
                    "query_end_s": 8854.411589232,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8854.511709485,
                    "query_end_s": 8854.541911486,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8854.642032727,
                    "query_end_s": 8854.670131557,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8854.770236286,
                    "query_end_s": 8854.796807651,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8854.896899652,
                    "query_end_s": 8854.932857214,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8855.032968081,
                    "query_end_s": 8855.059615693,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8855.160124696,
                    "query_end_s": 8855.216101886,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8855.31708425,
                    "query_end_s": 8855.356588374,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8855.456707777,
                    "query_end_s": 8855.509894364,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8855.610039563,
                    "query_end_s": 8855.638958943,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8855.739082602,
                    "query_end_s": 8855.77409279,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8855.87461709,
                    "query_end_s": 8855.901139768,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8856.001250322,
                    "query_end_s": 8856.033039615,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8856.133135978,
                    "query_end_s": 8856.15990054,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8856.260018375,
                    "query_end_s": 8856.285862192,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8856.385966066,
                    "query_end_s": 8856.414738444,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8856.515041601,
                    "query_end_s": 8856.546605245,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8856.646727551,
                    "query_end_s": 8856.671805404,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8856.771924957,
                    "query_end_s": 8856.797640588,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8856.897748268,
                    "query_end_s": 8856.925302818,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8857.025414312,
                    "query_end_s": 8857.05076083,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8857.150861922,
                    "query_end_s": 8857.180155535,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8857.280266699,
                    "query_end_s": 8857.308998391,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8857.409182545,
                    "query_end_s": 8857.444235424,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8857.544365407,
                    "query_end_s": 8857.577430285,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8857.677531821,
                    "query_end_s": 8857.707678086,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8857.807790517,
                    "query_end_s": 8857.835135322,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8857.935256656,
                    "query_end_s": 8857.964424844,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8858.064534361,
                    "query_end_s": 8858.093109409,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8858.19334582,
                    "query_end_s": 8858.225594378,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8858.326064813,
                    "query_end_s": 8858.368124305,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8858.468227382,
                    "query_end_s": 8858.499496534,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8858.599605673,
                    "query_end_s": 8858.624759021,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8858.724888968,
                    "query_end_s": 8858.759849227,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8858.86000919,
                    "query_end_s": 8858.921209709,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8859.02175854,
                    "query_end_s": 8859.058773623,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8859.159037953,
                    "query_end_s": 8859.188951007,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8859.289058196,
                    "query_end_s": 8859.320258827,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8859.42038745,
                    "query_end_s": 8859.453189225,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8859.453243155,
                    "query_end_s": 8859.475801919,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "es",
              "repeat": 3,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Hola, necesito ayuda con mi tita. Por favor confirme la fecha y la hora para ma\u00f1ana por la ma\u00f1ana. Muchas gracias por su ayuda. Hola, necesito ayuda con mi tita.",
              "language": "es",
              "language_probability": 0.5662669539451599,
              "latency_s": 6.399166024999431,
              "rtf": 0.5332638354166193,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 160.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8859.475969929,
                    "query_end_s": 8859.49825922,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8859.498377013,
                    "query_end_s": 8859.539200445,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8859.639307597,
                    "query_end_s": 8859.66750845,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8859.767623276,
                    "query_end_s": 8859.790922163,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8859.891133319,
                    "query_end_s": 8859.920434256,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8860.020559772,
                    "query_end_s": 8860.048781099,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8860.148979065,
                    "query_end_s": 8860.191795703,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8860.291929832,
                    "query_end_s": 8860.319459364,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8860.419606184,
                    "query_end_s": 8860.443728532,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8860.543849387,
                    "query_end_s": 8860.571284115,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8860.671418104,
                    "query_end_s": 8860.706413206,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8860.806525523,
                    "query_end_s": 8860.831816377,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8860.931947437,
                    "query_end_s": 8860.964017437,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8861.064127825,
                    "query_end_s": 8861.094402715,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8861.194809049,
                    "query_end_s": 8861.221515354,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8861.321633164,
                    "query_end_s": 8861.348632058,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8861.448742987,
                    "query_end_s": 8861.495074972,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8861.595179889,
                    "query_end_s": 8861.628986619,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8861.729045805,
                    "query_end_s": 8861.761219989,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8861.863039843,
                    "query_end_s": 8861.896838492,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8861.996934199,
                    "query_end_s": 8862.020096362,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8862.120270898,
                    "query_end_s": 8862.146058516,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8862.246160202,
                    "query_end_s": 8862.275181956,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8862.375301949,
                    "query_end_s": 8862.405104231,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8862.505165524,
                    "query_end_s": 8862.530072149,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8862.630224135,
                    "query_end_s": 8862.655792926,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8862.755900951,
                    "query_end_s": 8862.782723702,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8862.882835787,
                    "query_end_s": 8862.909319193,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8863.010045915,
                    "query_end_s": 8863.044586833,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8863.144692376,
                    "query_end_s": 8863.172084761,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8863.272195216,
                    "query_end_s": 8863.304815356,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8863.404925004,
                    "query_end_s": 8863.429934117,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8863.530059584,
                    "query_end_s": 8863.562506817,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8863.662628871,
                    "query_end_s": 8863.689395852,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8863.789505716,
                    "query_end_s": 8863.822198458,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8863.922300928,
                    "query_end_s": 8863.955759247,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8864.055885575,
                    "query_end_s": 8864.0845607,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8864.184650212,
                    "query_end_s": 8864.207768568,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8864.307885644,
                    "query_end_s": 8864.331820354,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8864.431922504,
                    "query_end_s": 8864.466523656,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8864.566633483,
                    "query_end_s": 8864.594418761,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8864.694531455,
                    "query_end_s": 8864.720384162,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8864.820500392,
                    "query_end_s": 8864.871829378,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8864.971989435,
                    "query_end_s": 8865.00280788,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8865.103080069,
                    "query_end_s": 8865.150115081,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8865.250246155,
                    "query_end_s": 8865.298266712,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8865.399548711,
                    "query_end_s": 8865.448121029,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8865.548263863,
                    "query_end_s": 8865.577456453,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8865.680060566,
                    "query_end_s": 8865.716461037,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8865.816594076,
                    "query_end_s": 8865.852233615,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8865.897721309,
                    "query_end_s": 8865.922823505,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 160.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            }
          ],
          "aggregate": {
            "successes": 3,
            "failures": 0,
            "latency_s_p50": 6.251168484999653,
            "latency_s_p95": 6.384366270999453,
            "rtf_p50": 0.5209307070833044,
            "rtf_p95": 0.5320305225832878
          }
        }
      ],
      "ok": true
    },
    {
      "model": "small",
      "requested_device": "cuda",
      "device_index": 0,
      "resolved_model_path": "/app/.cache/huggingface/hub/models--Systran--faster-whisper-small/snapshots/536b0662742c02347bc0e980a01041f333bce120",
      "compute_type": "float16",
      "supported_compute_types": [
        "float16",
        "float32",
        "int8",
        "int8_float16",
        "int8_float32"
      ],
      "load_s": 0.5968969139994442,
      "observed_device": "cuda",
      "observed_compute_type": "float16",
      "error": null,
      "profiles": [
        {
          "language": "en",
          "requested_duration_s": 4.0,
          "runs": [
            {
              "expected_language": "en",
              "repeat": 1,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date and...",
              "language": "en",
              "language_probability": 0.97802734375,
              "latency_s": 0.18246470099984435,
              "rtf": 0.04561617524996109,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 874.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8866.574606485,
                    "query_end_s": 8866.594989886,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 736.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8866.595109302,
                    "query_end_s": 8866.635073787,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 810.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8866.735168439,
                    "query_end_s": 8866.756566265,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 874.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8866.777684336,
                    "query_end_s": 8866.799721239,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 810.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "en",
              "repeat": 2,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date and...",
              "language": "en",
              "language_probability": 0.97802734375,
              "latency_s": 0.2052628609999374,
              "rtf": 0.05131571524998435,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 874.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8866.799780553,
                    "query_end_s": 8866.819995107,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 810.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8866.820129081,
                    "query_end_s": 8866.855027852,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 906.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8866.956039033,
                    "query_end_s": 8866.986200176,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 874.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8867.025891205,
                    "query_end_s": 8867.050529416,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 810.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "en",
              "repeat": 3,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date and...",
              "language": "en",
              "language_probability": 0.97802734375,
              "latency_s": 0.17806969600133016,
              "rtf": 0.04451742400033254,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 874.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8867.050594629,
                    "query_end_s": 8867.070130264,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 810.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8867.070227952,
                    "query_end_s": 8867.096117575,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 906.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8867.196207729,
                    "query_end_s": 8867.215778384,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 874.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8867.248448699,
                    "query_end_s": 8867.270464812,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 810.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            }
          ],
          "aggregate": {
            "successes": 3,
            "failures": 0,
            "latency_s_p50": 0.18246470099984435,
            "latency_s_p95": 0.2029830449999281,
            "rtf_p50": 0.04561617524996109,
            "rtf_p95": 0.05074576124998202
          }
        },
        {
          "language": "en",
          "requested_duration_s": 12.0,
          "runs": [
            {
              "expected_language": "en",
              "repeat": 1,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date and time for tomorrow morning. Thank you for your assistance. Hello, I need help with my appointment. Please confirm the date and time for tomorrow morning.",
              "language": "en",
              "language_probability": 0.986328125,
              "latency_s": 0.32653698200010695,
              "rtf": 0.02721141516667558,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 874.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8867.270589404,
                    "query_end_s": 8867.296596298,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 810.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8867.29708372,
                    "query_end_s": 8867.339182281,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 906.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8867.43929829,
                    "query_end_s": 8867.460194721,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 874.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8867.560302302,
                    "query_end_s": 8867.582113903,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 874.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8867.623757651,
                    "query_end_s": 8867.642960844,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 810.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "en",
              "repeat": 2,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date and time for tomorrow morning. Thank you for your assistance. Hello, I need help with my appointment. Please confirm the date and time for tomorrow morning.",
              "language": "en",
              "language_probability": 0.986328125,
              "latency_s": 0.32082336300118186,
              "rtf": 0.026735280250098487,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 874.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8867.643044782,
                    "query_end_s": 8867.663224536,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 810.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8867.663322183,
                    "query_end_s": 8867.696076817,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 810.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8867.796184441,
                    "query_end_s": 8867.815384427,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 874.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8867.915484971,
                    "query_end_s": 8867.936370464,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 874.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8867.984394561,
                    "query_end_s": 8868.006583207,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 810.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "en",
              "repeat": 3,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Hello, I need help with my appointment. Please confirm the date and time for tomorrow morning. Thank you for your assistance. Hello, I need help with my appointment. Please confirm the date and time for tomorrow morning.",
              "language": "en",
              "language_probability": 0.986328125,
              "latency_s": 0.2977761950005515,
              "rtf": 0.024814682916712627,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 874.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8868.00664818,
                    "query_end_s": 8868.027742626,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 810.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8868.027837049,
                    "query_end_s": 8868.056741422,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 906.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8868.156843426,
                    "query_end_s": 8868.177315885,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 874.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8868.277415193,
                    "query_end_s": 8868.297223511,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 874.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8868.325835727,
                    "query_end_s": 8868.346054246,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 810.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            }
          ],
          "aggregate": {
            "successes": 3,
            "failures": 0,
            "latency_s_p50": 0.32082336300118186,
            "latency_s_p95": 0.32596562010021446,
            "rtf_p50": 0.026735280250098487,
            "rtf_p95": 0.02716380167501787
          }
        },
        {
          "language": "es",
          "requested_duration_s": 4.0,
          "runs": [
            {
              "expected_language": "es",
              "repeat": 1,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "Hola, necesito ayuda con mi cita. Por favor, conf\u00ed.",
              "language": "es",
              "language_probability": 0.54931640625,
              "latency_s": 0.17607774200041604,
              "rtf": 0.04401943550010401,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 874.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8868.34614528,
                    "query_end_s": 8868.367146424,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 810.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8868.367247648,
                    "query_end_s": 8868.404461251,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 906.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8868.504559268,
                    "query_end_s": 8868.524259256,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 874.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8868.543461524,
                    "query_end_s": 8868.563327549,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 842.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "es",
              "repeat": 2,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "Hola, necesito ayuda con mi cita. Por favor, conf\u00ed.",
              "language": "es",
              "language_probability": 0.54931640625,
              "latency_s": 0.19001005400059512,
              "rtf": 0.04750251350014878,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 874.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8868.563398609,
                    "query_end_s": 8868.583893913,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 842.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8868.583973204,
                    "query_end_s": 8868.614419588,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 906.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8868.714523711,
                    "query_end_s": 8868.735403387,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 874.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8868.774102441,
                    "query_end_s": 8868.79373206,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 810.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "es",
              "repeat": 3,
              "duration_s": 4.0,
              "ok": true,
              "error": null,
              "text": "Hola, necesito ayuda con mi cita. Por favor, conf\u00ed.",
              "language": "es",
              "language_probability": 0.54931640625,
              "latency_s": 0.1885666010002751,
              "rtf": 0.04714165025006878,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 874.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8868.79379746,
                    "query_end_s": 8868.812684695,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 810.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8868.812771425,
                    "query_end_s": 8868.841064034,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 906.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8868.941158075,
                    "query_end_s": 8868.961862262,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 874.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8869.001450632,
                    "query_end_s": 8869.021813346,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 842.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            }
          ],
          "aggregate": {
            "successes": 3,
            "failures": 0,
            "latency_s_p50": 0.1885666010002751,
            "latency_s_p95": 0.18986570870056313,
            "rtf_p50": 0.04714165025006878,
            "rtf_p95": 0.04746642717514078
          }
        },
        {
          "language": "es",
          "requested_duration_s": 12.0,
          "runs": [
            {
              "expected_language": "es",
              "repeat": 1,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Hola, necesito ayuda con mi tita. Por favor confirme la fecha y la hora para ma\u00f1ana por la ma\u00f1ana. Muchas gracias por su ayuda. Hola, necesito ayuda con mi tita.",
              "language": "es",
              "language_probability": 0.57958984375,
              "latency_s": 0.298085935999552,
              "rtf": 0.024840494666629336,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 874.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8869.021895536,
                    "query_end_s": 8869.041774975,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 842.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8869.041866827,
                    "query_end_s": 8869.073094441,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 842.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8869.173183848,
                    "query_end_s": 8869.193960344,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 874.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8869.294085563,
                    "query_end_s": 8869.314381892,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 874.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8869.340083957,
                    "query_end_s": 8869.359992998,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 842.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "es",
              "repeat": 2,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Hola, necesito ayuda con mi tita. Por favor confirme la fecha y la hora para ma\u00f1ana por la ma\u00f1ana. Muchas gracias por su ayuda. Hola, necesito ayuda con mi tita.",
              "language": "es",
              "language_probability": 0.57958984375,
              "latency_s": 0.2841817649987206,
              "rtf": 0.023681813749893383,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 874.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8869.360069827,
                    "query_end_s": 8869.38113119,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 842.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8869.381249728,
                    "query_end_s": 8869.410550691,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 906.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8869.510649718,
                    "query_end_s": 8869.531251002,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 874.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8869.631352811,
                    "query_end_s": 8869.652065946,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 874.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8869.665560926,
                    "query_end_s": 8869.686076988,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 810.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            },
            {
              "expected_language": "es",
              "repeat": 3,
              "duration_s": 12.0,
              "ok": true,
              "error": null,
              "text": "Hola, necesito ayuda con mi tita. Por favor confirme la fecha y la hora para ma\u00f1ana por la ma\u00f1ana. Muchas gracias por su ayuda. Hola, necesito ayuda con mi tita.",
              "language": "es",
              "language_probability": 0.57958984375,
              "latency_s": 0.3011249200008024,
              "rtf": 0.025093743333400198,
              "language_matches": true,
              "gpu_memory": {
                "peak_decode_process_mib": 874.0,
                "samples": [
                  {
                    "phase": "before",
                    "query_start_s": 8869.686155697,
                    "query_end_s": 8869.705517505,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 810.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8869.705606594,
                    "query_end_s": 8869.736061307,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 906.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8869.836168938,
                    "query_end_s": 8869.855751554,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 874.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "decoding",
                    "query_start_s": 8869.95584904,
                    "query_end_s": 8869.984188065,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 874.0
                      }
                    ],
                    "error": null
                  },
                  {
                    "phase": "after",
                    "query_start_s": 8870.006914649,
                    "query_end_s": 8870.028164283,
                    "processes": [
                      {
                        "gpu_uuid": "GPU-3277ff4e-f21f-eef4-24af-0d291568e8c5",
                        "used_mib": 810.0
                      }
                    ],
                    "error": null
                  }
                ],
                "limitations": "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
              }
            }
          ],
          "aggregate": {
            "successes": 3,
            "failures": 0,
            "latency_s_p50": 0.298085935999552,
            "latency_s_p95": 0.30082102160067736,
            "rtf_p50": 0.024840494666629336,
            "rtf_p95": 0.02506841846672311
          }
        }
      ],
      "ok": true
    }
  ]
}
```

## Telemetry limitations

nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID rows are unknown, not zero. Before/after samples are excluded from decode peaks. Only queries wholly inside the timed decode window contribute to its peak. Memory includes the loaded model, CUDA context, and allocator caches; it does not prove GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers.

