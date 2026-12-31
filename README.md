# MOC Beam and Amber benchmarks

Measured results from Project MOC. This repository contains benchmark reports and the corresponding measurement data. For questions or trial requests, contact [MOC support](mailto:moc.trials.support@gmail.com).

## Beam · Local inference

Qwen3-1.7B BF16 with llama.cpp on one NVIDIA RTX 4060 Laptop GPU (8 GB), measured December 31, 2026. Both runs used seed 42, a 2,048-token context, a 16-token prompt and 127 generated tokens.

| Metric | Stock BF16 | Beam | Change |
| --- | ---: | ---: | ---: |
| Sampled peak VRAM | 4,891 MiB | 4,459 MiB | −432 MiB |
| Decode speed | 44.91 tok/s | 47.81 tok/s | +6.46% |
| Prompt evaluation | 33.14 ms | 48.66 ms | +15.52 ms |

The measured weight data shrank by 24.93%. All 84 tested tensors matched bit for bit after unpacking. These figures describe one paired run. [Beam measurements](receipts/beam.json)

## Amber · Cold storage

Model storage measurements on an NVIDIA RTX PRO 5000 Blackwell, December 30, 2026.

| Model | Precision | Original | Stored | Reduction |
| --- | --- | ---: | ---: | ---: |
| Qwen3-32B | BF16 | 61.024 GiB | 43.472 GiB | 28.76% |
| Qwen3-14B | BF16 | 27.508 GiB | 19.707 GiB | 28.36% |
| Qwen3-30B-A3B | FP8 | 30.217 GiB | 27.711 GiB | 8.29% |

All three storage round trips had zero bit differences. [Amber measurements](receipts/amber.json)
