# DFlash-STeP: 52-Layer Muse Glimmer 1.5 + DFlash-2 on 8 GB GPUs

Heterogeneous 52-layer inference engine for **Muse Glimmer 1.5 (27.85B dense text trunk)** paired with the untrimmed **5-layer DFlash-2** speculative drafter. Targets legacy 8 GB Polaris GPUs (**Radeon RX 570, `gfx803`**, OpenCL) and Zen 2 CPUs (**Ryzen 7 3700X**, AVX2/FMA) under Windows WDDM, with a calibrated cross-machine speed predictor and a self-contained **Google Colab Tesla T4** notebook.

**Key results at a glance:**
- **Lower quantization drift than BF16-head `INT4 g=256`:** On the 25-prompt `table3` benchmark, `08_q4` reaches **Mean KL `2.037e-05`** (**37% lower** than `03b_int4` at `3.252e-05`, `0/25` top-1 flips) while also quantizing `lm_head` to `INT4-g128`.
- **80×–154× faster than BF16 NVMe streaming:** `2.39–4.59 tok/s` measured in `4.81 GiB` VRAM `fit` mode (`phase2b_opt_results.json`) vs `0.030 tok/s` (`03b` double-buffered AVX2) and `33×–63×` faster than `04` BF16+DFlash-2 (`0.061–0.073 tok/s`).
- **Live Free Colab Tesla T4 validation:** All 208/208 tensors + `lm_head` + 5L DFlash-2 fit inside **`14.08 / 14.56 GiB`** VRAM. Coalesced `[K/8, N]` `int32` Triton W4A16 kernels reach **`202.3 GB/s`** on `lm_head` (`M=1`, `3.32 ms`), delivering **`9.64 tok/s`** AR and **`11.28–12.50 tok/s`** speculative math/logic/code (`20/20` exact outputs).
- **Four reproducible negative findings** and an analysis of the `W4A8` non-Lipschitz `lrintf()` cascade.

---

## Architecture

- **Vertical SwiGLU column split (`pack_52layers.py`):** Post-norm-aware activation saliency over 659 calibration tokens splits each layer's 19,968 FFN channels into `I_gpu = 4,096` (20.5% of channels, capturing 31.3%–47.2% of saliency) in VRAM and `I_cpu = 15,872` in DDR4. `post_feedforward_layernorm` runs after summing `y_gpu + y_cpu`.
- **Polaris OpenCL INT4-g128 GPU kernels (`gpu_opencl_q4.c`):** Zero-SDK `OpenCL.dll` loader with wavefront-64 coalesced reads and `-cl-mad-enable` full-rate `v_mad_f32` (`5.19 TFLOP/s` vs 1/4-rate `v_fma_f32`). Sustains **`190.3 GB/s`** (85% GDDR5 peak) on the 202,048-vocab `lm_head` at `M=1` (`3.64 ms`).
- **Zen 2 AVX2 CPU tail engine (`cpu_avx2_morsel.c`):** Persistent CCX-pinned thread pool with hybrid spin + `WaitOnAddress`, lock-free atomic work stealing, and persistent 32B-aligned scratch buffers. Supports two dense tails:
  - `q4` (`Q4×Q8-g128`, 168.4 MB/layer)
  - `q2_tmac` (`Q2_Hadamard256 T-MAC`, 99.0 MB/layer, 41% smaller)
- **Untrimmed 5L DFlash-2 (`dag_engine.py`):** Taps target layers `[1, 13, 25, 37, 49]`, packs the 10 grouped convolution projections in-memory to `INT4-g128` on GPU (`FastDFlashGroupedConv`), and supports `chain`, early-fork bilinear `tree` (`T=16`), and Best-First `bf_T16` decoding with exact in-place KV compaction.
- **WDDM zero-spill guard (`--vram-mode {fit, full}`):** Queries Windows `Dedicated Usage` before allocation and overflows excess `Q4` tensors to CPU `Q4×Q8` (`fit` mode) with zero Shared GPU spill.

---

## Results

![Cross-machine roofline and compute-vs-acceptance gap](paper_draft/figures/fig1_vram_cliff_and_roofline.png)

### 1. 25-Prompt `table3` Quantization Drift vs. BF16 (`table3_08_audit.json`)

Sentinel check against `A_03_math.pt` (UTC date-pinned `2026-12-24`): `max|Δ| = 0.000000`, top-1 match.

| Mode | Mean KL | Max \|Δ\| | Top-1 Flip* | Quantization Recipe |
|---|---:|---:|---:|---|
| `03b_int8` (ref) | `4.492e-07` | `3.0312` | `0.0%` (0/25) | BF16 head + INT8 g=256 trunk |
| `03b_int4` (ref) | `3.252e-05` | `11.1875` | `0.0%` (0/25) | BF16 head + INT4 g=256 trunk |
| **`08_q4`** (ours) | **`2.037e-05`** | **`8.2724`** | `0.0%` (0/25) | INT4-g128 head/Attn/`I_gpu` + `I_cpu` Q4×Q8-g128 |
| **`08_q2_tmac`** (ours) | `6.976e-05` | `11.4738` | `0.0%` (0/25) | INT4-g128 head/Attn/`I_gpu` + `I_cpu` Q2_H256-g64 |

*\*Because the `table3` chat wrapper ends at `<|start|>assistant`, unmodified BF16 emits routing token `" to"` (`id=328`) on all 25/25 prompts with an 8.38–15.41 logit margin (mean 12.68). Full-vocab Mean KL and multi-token exact-prefix parity (`24/24` math, `19/24` factual, `12/24` coding for `08_q4`) are therefore the real semantic quality gates.*

![Quantization drift and W4A8 error cascade](paper_draft/figures/fig3_quality_and_cascade.png)

### 2. End-to-End RX 570 + Ryzen 7 3700X Throughput (`phase2b_opt_results.json`)

| Configuration | VRAM (GiB) | Draft / Verify (ms) | `2+2` (tok/s) | Code (tok/s) | `A_03_math` KL |
|---|---:|---|---:|---:|---:|
| `03b` BF16 NVMe (ref) | `0.00` | — | `0.030` | `0.030` | `0.000` |
| `04` BF16+DFlash-2 (ref) | `0.00` | — | `0.061–0.073` | `0.061–0.073` | `0.000` |
| `08_q4` low-VRAM `fit` | `1.78` | `295 / 1818` | `3.43` | `2.22` | `2.195e-06` |
| `08_q2_tmac` low-VRAM `fit` | `1.81` | `325 / 2130` | `1.94` | `1.36` | `2.645e-06` |
| **`08_q2_tmac` opt `fit` (8T)** | `4.58` | `141.0 / 966.8` | **`4.29`** | **`2.77`** | `2.666e-06` |
| **`08_q4` opt `fit` (7T)** | `4.81` | `159.7 / 1421.0` | **`4.59`** | **`2.39`** | **`1.920e-06`** |

CPU `Q2_TMAC` batch scaling (8T, DDR4-2400) reaches **`41.4 raw tok/s` at `M=16`** (`386.7 ms` for 52L), confirming that speculative rejection—not raw CPU GEMM compute—is the dominant bottleneck.

### 3. Live Google Colab Tesla T4 (`14.56 GiB`, `colab_t4_audit_results.json`)

All 208/208 target tensors, `lm_head`, and untrimmed 5L DFlash-2 fit inside **`14.08 GiB`** VRAM (`cpu_overflow=0`). Replacing the uncoalesced scalar Triton starter kernel with stride-1 coalesced `[K/8, N]` `int32` packing sped up `lm_head` (`M=1`) from `47.46 ms` (`14.2 GB/s`) to **`3.32 ms` (`202.3 GB/s`, 14.3×)** and `m1_ar` from `0.30` to **`9.64 tok/s` (32.1×)**.

| Prompt | `m1_ar` | `chain` | `tree` | `best_first_T16` | Output |
|---|---:|---:|---:|---:|---|
| `P0_math` (`2+2`) | `9.64` | `9.11` | `9.40` | **`11.66`** (`A=5.38`) | `"4"` |
| `P1_math` (`3+3`) | `8.96` | `8.31` | `10.09` | **`11.28`** (`A=5.38`) | `"6"` |
| `P2_logic` (`2 > 3`) | `8.56` | `10.40` | **`12.50`** (`A=6.14`) | `11.71` (`A=6.07`) | `"No, because 2 is less than 3."` |
| `P3_essay` (cows) | **`8.28`** | `5.65` | `5.64` | `6.59` (`A=2.58`) | Clean factual essay |
| `P4_code` (binary search) | `8.23` | `8.80` | `11.28` | **`12.49`** (`A=5.79`) | Typed Python function |

### 4. Calibrated 12-Machine Speed Predictions (`hardware_predictions.json`)

Self-calibrated against measured RX 570 `phase2b_opt_results.json` (`q4` error `-6.0%`, `q2_tmac` sweep error `-2.4%`). Run `python predict_hardware.py --custom ...` for any machine.

| Machine | Regime | `M=1` AR | Code (`A=3.65`) | Math (`A=6.25`) | `A=9.4` |
|---|---|---:|---:|---:|---:|
| RX 570 8 GB (`4.81 GiB fit`) + DDR4-2400* | Hybrid VRAM+RAM | 1.7 | 2.5 | 4.3 | 6.5 |
| RX 570 8 GB (`6.11 GiB full`) + XMP-3200 | Hybrid VRAM+RAM | 2.4 | 3.2 | 5.4 | 8.2 |
| CPU-Only 32 GB DDR5-5600 (AVX-512) | CPU RAM Only | 3.8 | 5.5 | 9.5 | 14.2 |
| RTX 3060 12 GB + DDR4-3200 | Hybrid VRAM+RAM | 4.2 | 5.0 | 8.6 | 12.9 |
| Apple M2 Pro 32 GB (Unified) | Unified GPU | 9.3 | 17.3 | 29.6 | 44.5 |
| Apple M4 Pro 24 GB (Unified) | Unified GPU | 11.9 | 22.5 | 38.5 | 58.0 |
| RTX 4060 Ti 16 GB | 100% GPU VRAM | 13.4 | 41.7 | 71.4 | 107.4 |
| Free Google Colab Tesla T4 16 GB | 100% GPU VRAM | 14.5 | 45.3 | 77.6 | 116.7 |
| Apple M4 Max 48 GB (Unified) | Unified GPU | 19.6 | 39.5 | 67.7 | 101.8 |
| RTX 4070 Ti Super 16 GB | 100% GPU VRAM | 24.9 | 76.8 | 131.5 | 197.8 |
| RTX 3090 24 GB | 100% GPU VRAM | 30.6 | 93.5 | 160.0 | 240.7 |
| RTX 4090 24 GB | 100% GPU VRAM | 31.9 | 97.3 | 166.6 | 250.6 |

*\*Measured calibration anchor. Non-anchor GPU rows assume coalesced fused W4A16 kernels at both `M=1` and `M=16`.*

---

## Negative Findings & Numerical Notes

![Negative ablations and sparse Q2 comparison](paper_draft/figures/fig2_negative_ablations.png)

1. **Standalone 5L DFlash-2 loses reasoning:** Reaches 215–224 tok/s on DirectML via a pre-RoPE KV bridge but fails basic arithmetic (`2+2 -> 7`) and produces out-of-distribution text.
2. **Runtime-screened sparse `Q2` capsules are slower and lossier:** At `M=16` on 8 Zen 2 threads, screening 30%/50% of `I_cpu` takes `31.26 / 46.82 ms/layer` vs `7.44 ms/layer` for dense `Q2_TMAC`, while lowering residual cosine (`0.988 / 0.984` vs `0.9944`).
3. **VRAM-only 52L drafting (`STeP-Cascade`) collapses:** A rank-32 dual-ridge adapter achieves `0.9686` per-layer FFN cosine yet drops to `33.8%` held-out end-to-end top-1 agreement (`1.05–1.27 tok/s`, `A_eff=1.91–2.38`).
4. **Wide blind trees (`T=32, 48`) pay a verify tax:** Verify latency triples (`843–958 ms` → `2,437–2,611 ms`) for negligible `A_eff` gain. Best-First `T=16` (`bf_T16`) lifts prose throughput **`+37.5%`** (`2.61 → 3.59 tok/s`) at zero extra VRAM.
5. **`W4A8` non-Lipschitz `lrintf()` cascade:** Even with bit-exact kernels (`causal vs tree_mask = 0.0`, `lm_head M=16 vs M=1 = 0.0`), discontinuous `lrintf(x/s)` INT8 activation rounding amplifies a `5.84e-06` diff at `L00` to `2.042` at `L51`, explaining occasional near-tie greedy flips between `chain` and `tree`.

---

## Quickstart

```powershell
# 1. Build native OpenCL GPU + AVX2 CPU kernels (Windows)
cmd /c .\build_gpu_opencl.cmd
cmd /c .\build_cpu_avx2.cmd

# 2. Run the cross-machine speed predictor (no model weights required)
python .\predict_hardware.py

# 3. Launch the local SSE telemetry UI (http://127.0.0.1:8002)
powershell -NoProfile -ExecutionPolicy Bypass -File .\serve_8002.ps1 -Tier q4 -VramMode fit -Threads 7

# Full-VRAM mode (after closing GPU-heavy desktop apps; >= 6.12 GiB free VRAM required)
powershell -NoProfile -ExecutionPolicy Bypass -File .\serve_8002.ps1 -Tier q2_tmac -VramMode full -Threads 8

# Status / Stop / Restart
powershell -NoProfile -ExecutionPolicy Bypass -File .\serve_8002.ps1 -Status
powershell -NoProfile -ExecutionPolicy Bypass -File .\serve_8002.ps1 -Stop
powershell -NoProfile -ExecutionPolicy Bypass -File .\serve_8002.ps1 -Restart -Tier q4
```

**Reproducing audits:**
```powershell
python -u .\phase1_shootout.py
python -u .\pack_52layers.py
python -u .\audit_phase2.py
python -u .\audit_table3_25prompts.py
python -u .\bench_phase2b_opt.py
python -u .\probe_step_cascade.py
python -u .\test_server_8002.py
```

**Google Colab T4:** Open [glimmer_dflash_colab_t4.ipynb](glimmer_dflash_colab_t4.ipynb) in Colab, select **T4 GPU**, and click **Run all**.

---

## Repository Layout

| Path | Description |
|---|---|
| [gpu_opencl_q4.c](gpu_opencl_q4.c) / [build_gpu_opencl.cmd](build_gpu_opencl.cmd) | Polaris OpenCL `INT4-g128` wavefront-64 kernels |
| [cpu_avx2_morsel.c](cpu_avx2_morsel.c) / [build_cpu_avx2.cmd](build_cpu_avx2.cmd) | Zen 2 AVX2 `Q4×Q8` and `Q2_H256 T-MAC` morsel engine |
| [pack_52layers.py](pack_52layers.py) | Offline saliency calibrator and layer/head/DFlash-2 packer |
| [dag_engine.py](dag_engine.py) | 52-layer runtime, 16-node bilinear tree, and KV compaction |
| [server_8002.py](server_8002.py) / [serve_8002.ps1](serve_8002.ps1) / [test_server_8002.py](test_server_8002.py) | Live SSE telemetry UI and Windows launcher |
| [predict_hardware.py](predict_hardware.py) / [hardware_predictions.json](hardware_predictions.json) | Calibrated 12-machine roofline speed predictor |
| [glimmer_dflash_colab_t4.ipynb](glimmer_dflash_colab_t4.ipynb) / [colab_t4_audit_results.json](colab_t4_audit_results.json) | Coalesced Triton W4A16 Colab T4 notebook and measured audit |
| [phase1_shootout.py](phase1_shootout.py) / [phase1_results.json](phase1_results.json) | Single-layer kernel micro-benchmarks |
| [audit_phase2.py](audit_phase2.py) / [phase2_audit_results.json](phase2_audit_results.json) | Full 52-layer parity and 5-prompt suite |
| [audit_table3_25prompts.py](audit_table3_25prompts.py) / [table3_08_audit.json](table3_08_audit.json) / [table3_08_summary.csv](table3_08_summary.csv) | 25-prompt BF16 KL drift evaluation |
| [bench_phase2b_opt.py](bench_phase2b_opt.py) / [phase2b_opt_results.json](phase2b_opt_results.json) | Post-optimization 8T CPU scaling and high-VRAM `fit` runs |
| [probe_step_cascade.py](probe_step_cascade.py) / [step_cascade_probe.json](step_cascade_probe.json) | `STeP-Cascade` and tree topology ablations |
| [paper_draft/main.tex](paper_draft/main.tex) / [paper_tables.tex](paper_tables.tex) / [paper_draft/make_plots.py](paper_draft/make_plots.py) | Full two-column LaTeX paper, tables, and figure generator |

---

## Citation & License

Licensed under **Apache-2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Model weights are not redistributed.

```bibtex
@software{kafle2026dflashstep,
  author  = {Kafle, Samrat},
  title   = {DFlash-STeP: Asymmetric 4-Bit/2-Bit Heterogeneous Speculative Verification for 28B Dense Models on 8 GB GPUs},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/KindPinningFinalBoss/dflash-step-52layer},
  license = {Apache-2.0}
}
```
