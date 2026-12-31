# Muse-Glimmer-1.5-30B Zero-Training Weight-Space Programming (WSP) Bundle v1.2.0

Reproducible zero-training Weight-Space Programming (WSP) toolkit, portable `.safetensors` patches, and SHA-256 Kaggle TPU v5e-8 / T4x2 receipts for `meta-models/Muse-Glimmer-1.5-30B` (29.78B dense).

## Highlights
- **Stacked `Perm-G256-WSP → PQ-BA-WSC` (Phase 5 Verified):** Beats BOTH individual methods on **52/52 layers (100%)** — **`+5.910%`** mean / **`+15.221%`** max (`L51`) `down_proj` INT4-G256 MSE drop vs. `+2.470%` (PQ only) and `+4.573%` (Perm only) (SHA-256: `35750e7e07bc0d68f137b901516ff7d400329980f090773c5c7c23b44cf8e984`).
- **Perm-G256-WSP (Novel Primitive):** Exact SwiGLU neuron permutation symmetry across **20.733B params (52/52 layers won)** — `+4.573%` mean / `+13.712%` max (`L51`) `down_proj` INT4-G256 MSE drop at `2.86e-06` BF16 drift (SHA-256: `fb18a0a62fc41d9d41886218949e6b9296f84f684bc2b649eaad03c9496a9a95`).
- **Full-Surface `PQ-BA-WSC` (94.78% Coverage):** **28.224B params / 639 tensors** conditioned under per-superblock Frobenius trust regions — `+1.666%` mean / `+8.897%` max INT4-G256 MSE drop (SHA-256: `d3af08bb733418dd3d835cf0ed74520a77f597800b69d603c9e859d291784f91`).
- **Track 2 Hardware-Aligned Carve Indices:** 256-multiple `intermediate_size` masks (`17920` = -2.127B / 93.17% retained energy; `16896` = -3.190B / 89.21% retained energy).

## 1-Click Patching (<2 GB RAM)
```bash
python3 apply_wsp_patch.py \
  --src_dir /path/to/Muse-Glimmer-1.5-30B \
  --dst_dir /path/to/Muse-Glimmer-1.5-30B-WSP \
  --perm_safetensors patches/muse_glimmer_15_30b_perm_g256_wsp.safetensors \
  --perm_scales_safetensors patches/muse_glimmer_15_30b_perm_g256_scales.safetensors \
  --trust_regions receipts/superblock_trust_regions.json
```

---

## Phase 6 — Live Behavioral WSP on the `L48–L51` Control Manifold (`v1.1.0`)

Live forward-pass contrast-pair probing and held-out evaluation on `meta-models/Muse-Glimmer-1.5-30B-INT4` (Kaggle Tesla T4×2, official stochastic sampling `temp=1.0, top_p=0.95, top_k=64`).

### 1. Geometric Discovery: 12× Manifold Concentration + Zero Echo Traps
- Across `L48–L51`, **55.9%–76.5%** of the 4,096-D overthinking-vs-decisive direction sits inside just the **top-16 singular vectors** of `self_attn.gate_proj` (`L48`: `73.04%`, `L50`: `76.54%` — **11.7×–12.2×** above the `6.25%` random baseline).
- Orthogonalizing against `FINAL_ANSWER` (`to=user`) activations retained **79.4%–89.2%** of the steering signal and produced **0 / 108 Final-Answer Echo Traps** across all v1 + v2 runs.

### 2. Bidirectional Causal Dose-Response & Verified v2 Winner (`p6v2_neg_8.0`)
- **v1 Positive-Alpha Sweep (`alpha = 0 → +5.0`, `bs=4`, 4.37 hrs):** Monotonically *increased* reasoning length (`931 → 955 → 1001 → 1053` chars, `+13.1%`), revealing a sigmoid-gate sign inversion; the Auto-Revert Gate cleanly reverted to `stock`.
- **v2 Sign-Flip Sweep (`alpha = 0 → -12.0`, `bs=12`, 1.93 hrs):** Reversing the sign selected **`p6v2_neg_8.0` (`alpha = -8.0`)**, improving all four metrics simultaneously over paired `stock`:

| Arm (v2, `bs=12`) | $\alpha$ | Held-Out Acc | Clean-EOS | Echo Traps | Mean Tokens | Median Tokens | Mean Reasoning Chars |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stock` | `0.0` | 9/12 (75.0%) | 9/12 (75.0%) | 0 | 271.08 | 301.5 | 978.8 |
| `p6v2_neg_2.5` | `-2.5` | 10/12 (83.3%) | 10/12 (83.3%) | 0 | 275.67 | 315.0 | 999.0 |
| `p6v2_neg_5.0` | `-5.0` | 9/12 (75.0%) | 8/12 (66.7%) | 0 | 289.58 | 308.0 | 1050.2 |
| **`p6v2_neg_8.0` (Selected)** | **`-8.0`** | **10/12 (83.3%)** | **10/12 (83.3%)** | **0** | **263.58 (-2.8%)** | **280.0 (-7.1%)** | **915.3 (-6.5%)** |
| `p6v2_neg_12.0` | `-12.0` | 10/12 (83.3%) | 10/12 (83.3%) | 0 | 289.67 | 297.5 | 1059.3 |

*Statistical note:* At `N=12` under official stochastic sampling (`temp=1.0`), single-seed accuracy carries ~±8% sampling variance. `p6_behavioral_wsp_delta.safetensors` (`599 KB`, SHA-256 `81722f3e8103ff29beff35a349ac7e2a19e7c7d3b7559db522a6722cfffc29d4`) is shipped as an **opt-in behavioral module** (`--behavioral-delta`), cleanly decoupled from the deterministic Phases 2+3+5 structural stack (`+5.910%` mean / `+15.221%` max INT4-G256 MSE drop on 52/52 layers).

---

## Phase 7 (`v1.2.0`): 3-Seed Validation, Zero-Contrast `SELFWRITE`, & Decoding-Reach Control

Executed on `meta-models/Muse-Glimmer-1.5-30B` (INT4 across 2×Tesla T4, 144 live 30B rollouts across seeds `[2026, 2027, 2028]`). All artifacts and SHA-256 receipts are in [`results/phase7/`](results/phase7/).

| Configuration | Steering / Effort | Avg Acc @ 3 | Pass @ 3 | Clean-EOS | Avg Tokens | Echo Traps | Held-Out Seeds (`2027+2028`) |
|---|---|---:|---:|---:|---:|---:|---|
| `stock_medium` | `effort=medium`, `alpha=0` | `77.78%` (±3.93%) | `10/12` | `77.78%` | `270.06` | `0/36` | — |
| **`p6v2_neg_8.0`** | `effort=medium`, `alpha=-8.0` (599 KB delta) | **`88.89%`** (±3.93%, **+11.11 pp**) | **`11/12`** | **`88.89%`** | `262.89` | **`0/36`** | **`91.67%`** (won 3/3 seeds; rescued `sci_2`) |
| `p7_selfwrite_gen1` | Self-traced (Seed 2026, 0 contrast pairs) | `80.55%` | `10/12` | — | — | `0/36` | `83.33%` (`+4.17 pp` vs `79.16%`) |
| `decoding_control_low` | `effort=low`, 0 weight edits | `94.45%` | `12/12` | `91.67%` | `120.25` | — | `0` beyond-decoding-reach problems (`arXiv:2611.38097` replicated at 30B) |

### Phase 7 SHA-256 Receipts
- `results/phase7/p7_selfwrite_delta.safetensors`: `c1dba202e4790108b672192932c43e184ce1d576c060712751ee05df2af9cda0`
- `results/phase7/p7_selfwrite_reach_summary.json`: `7b6f1420e097a7ca83b527546799557815df3dd3d5a930522cde06bfc914fc7b`
- `results/phase7/p7_all_transcripts.json`: `c5d5aa52863c4e8ead344f6228b65ef6ac83ef74f57f8d201401ddd110a6a22d`
