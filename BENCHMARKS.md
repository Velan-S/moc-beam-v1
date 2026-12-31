# MOC Beam v1 — Verified Benchmarks & Receipts

All measurements below are taken directly from committed hardware runs. We report both wins and near-parity/regression cases honestly.

---

## 1. Consumer GPU: NVIDIA GeForce RTX 4060 Laptop (`8 GB GDDR6`, `272 GB/s`)

- **Workload:** L2-flushed single-token (`M=1`) BF16 linear projections on synthetic matrices with LLM dimensions.
- **Baseline:** Stock NVIDIA `cuBLAS` BF16.
- **Compression:** `12.03 bits/weight` average (about 25% smaller packed tensors). The timing run measured output similarity.
- **Machine-readable receipt:** [`receipts/rtx4060_beam_v1.json`](receipts/rtx4060_beam_v1.json)

| Model / Layer | Shape (`N × K`) | Raw BF16 (MiB) | `MOC Beam v1` (MiB) | `cuBLAS` (µs) | **`MOC Beam v1` (µs)** | Speedup vs `cuBLAS` | Eff. BF16 BW (GB/s) | Cosine Sim |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-4B qkv_proj` | `4096 × 2560` | `20.0` | `15.0` | `123.90` | **`95.23`** | **`1.301×`** | `220.2` | `1.0000001` |
| `Qwen3-4B gate_up_proj` | `19456 × 2560` | `95.0` | `71.4` | `432.13` | **`400.38`** | **`1.079×`** | `248.8` | `1.0000000` |
| `Qwen3-4B down_proj` | `2560 × 9728` | `47.5` | `35.7` | `237.57` | **`234.50`** | **`1.013×`** | `212.4` | `0.9999999` |
| `Llama-8B qkv_proj` | `6144 × 4096` | `48.0` | `36.1` | `239.62` | **`216.06`** | **`1.109×`** | `233.0` | `1.0000000` |
| `Llama-8B gate_up_proj` | `28672 × 4096` | `224.0` | `168.4` | `966.66` | **`801.79`** | **`1.206×`** | **`292.9`** | `0.9999999` |
| `Llama-8B down_proj` | `4096 × 14336` | `112.0` | `84.2` | `501.76` | **`450.56`** | **`1.114×`** | `260.7` | `1.0000000` |
| `Qwen3-14B down_proj` | `5120 × 17408` | `170.0` | `127.8` | `742.40` | **`655.36`** | **`1.133×`** | **`272.0`** | `1.0000000` |

**Summary:** `7 / 7` wins vs. `cuBLAS` (`1.013×` to `1.301×`). On `Llama-8B gate_up_proj`, effective BF16 weight bandwidth reached **`292.9 GB/s`** on a GPU with `272 GB/s` theoretical GDDR6 peak.

---

## 2. Data-Center GPU: NVIDIA H100 `80 GB` HBM3

- **Workload:** Synthetic BF16 projections matching `Qwen3-32B` MLP dimensions.
- **Baseline:** Stock NVIDIA `cuBLAS` BF16.
- **Compression:** `1.3296×` (`~12.03 bits/weight`, `u16_diff = 0`).
- **Machine-readable receipt:** [`receipts/h100_beam_v1.json`](receipts/h100_beam_v1.json)

| Layer | Batch (`M`) | `cuBLAS` (µs) | `MOC Beam v1` (µs) | Latency Ratio (`Beam / cuBLAS`) | Result | Min Cosine Sim |
|---|---:|---:|---:|---:|---|---:|
| `gate_up_proj` | `1` | `134.29` | **`117.39`** | **`0.874×`** | **WIN (`1.14×` faster)** | `0.9999998` |
| `gate_up_proj` | `8` | `133.32` | **`122.84`** | **`0.921×`** | **WIN (`1.09×` faster)** | `0.9999998` |
| `down_proj` | `1` | `66.90` | `67.15` | `1.004×` | Parity (`+0.25 µs`) | `0.9999998` |
| `down_proj` | `8` | `66.99` | `70.07` | `1.046×` | Slightly slower (`+3.08 µs`) | `0.9999998` |

---

## 3. MOC Amber cold storage (`bit_diff = 0`)

- **Workload:** Model storage compression and GPU unpack speed on an RTX PRO 5000 Blackwell. Timing excludes transfers and disk I/O.
- **Machine-readable receipt:** [`receipts/amber.json`](receipts/amber.json)

| Model | Dtype | Raw Size (GiB) | Packed Size (GiB) | Size Saved | Bits / Weight | Unpack Speed | `bit_diff` |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-32B` | `BF16` | `61.024` | **`43.472`** | **`−28.76%`** | `11.398` | **`360.3 GB/s`** | **`0`** |
| `Qwen3-14B` | `BF16` | `27.508` | **`19.707`** | **`−28.36%`** | `11.463` | **`330.2 GB/s`** | **`0`** |
| `Qwen3-30B-A3B` | `FP8` | `30.217` | **`27.711`** | **`−8.29%`** | `7.280` | — | **`0`** |

---

## 4. Scope of the checks

The H100 test covered two synthetic weight matrices and 10 projection shapes. The table shows four small-batch cases. Two of ten shapes beat cuBLAS. The weight round trips were exact. Matrix multiplication can differ with accumulation order.

The RTX 4060 figures use raw BF16 bytes divided by elapsed time. This effective bandwidth can exceed physical memory bandwidth. These standalone measurements cover individual projections. See the [end-to-end test](README.md) for model-level VRAM and generation speed.
