# MOC Beam v1

**Lossless, bit-exact BF16 weight compression for `llama.cpp` on consumer GPUs.**

On one RTX 4060 Laptop GPU, Beam reduced peak VRAM by 432 MiB and increased decode speed by 6.5% on Qwen3-1.7B BF16. Prompt evaluation took 15.52 ms longer.

[Request trial access](https://moc-beam-trial.impressivepier8192.chatgpt.site) · [Full benchmarks](BENCHMARKS.md) · [Compatibility](COMPATIBILITY.md) · [Contact MOC](mailto:moc.trials.support@gmail.com)

---

## End-to-End Result (`Qwen3-1.7B-BF16.gguf`)

Measured with the `llama.cpp` runner on an **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)** (`seed=42`, `context=2048`, `16`-token prompt, `127` generated tokens). Machine-readable receipt: [`receipts/beam.json`](receipts/beam.json).

| Metric | Stock BF16 | **MOC Beam v1** | Delta |
|---|---:|---:|---:|
| **Peak GPU VRAM (sampled)** | `4891 MiB` | **`4459 MiB`** | **`-432 MiB`** (`-420 MiB` peak−start) |
| **Decode speed** | `44.91 tok/s` (`22.27 ms/tok`) | **`47.81 tok/s`** (`20.92 ms/tok`) | **`+6.5%` (`1.065×`)** |
| **Total wall time** (`16` prompt + `127` gen) | `2861.14 ms` | **`2705.20 ms`** | **`-155.94 ms`** |
| **Prompt eval (`16` tokens)** | **`33.14 ms`** (`482.76 tok/s`) | `48.66 ms` (`328.84 tok/s`) | `+15.52 ms` |
| **Packed FFN weights (`84` tensors)** | `2016.0 MiB` | **`1513.4 MiB`** | **`-24.93%`** (`12.011 bits/weight`) |
| **Weight round-trip accuracy** | baseline | **`u16_diff = 0`** | Bit-exact (`min_cos = 0.99999976`) |

### Standalone Linear Microbenchmarks

| GPU | Workload | Result vs `cuBLAS` BF16 |
|---|---|---|
| RTX 4060 Laptop (`8 GB`) | 7 LLM FFN/QKV shapes (`M=1`) | **7/7 wins (`1.013×`–`1.301×`)**, peak `292.9 GB/s` effective BF16 BW |
| H100 `80 GB` | `Qwen3-32B` MLP shapes | Mixed (`2/10` shapes beat cuBLAS; `gate_up_proj` `M=1` **`1.14×`**, `down_proj` `M=8` `0.956×`) |

See [the full benchmarks](BENCHMARKS.md) for the individual measurements and test conditions.

---

## MOC Amber · Cold storage

Model storage measurements on an NVIDIA RTX PRO 5000 Blackwell, December 30, 2026.

| Model | Precision | Original | Stored | Reduction |
| --- | --- | ---: | ---: | ---: |
| Qwen3-32B | BF16 | 61.024 GiB | 43.472 GiB | 28.76% |
| Qwen3-14B | BF16 | 27.508 GiB | 19.707 GiB | 28.36% |
| Qwen3-30B-A3B | FP8 | 30.217 GiB | 27.711 GiB | 8.29% |

All three storage round trips had zero bit differences. [Amber measurements](receipts/amber.json)

## Trial access

The project owner handles distribution directly. [Request access](https://moc-beam-trial.impressivepier8192.chatgpt.site) for personal, non-commercial evaluation.
