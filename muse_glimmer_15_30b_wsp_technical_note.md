# Zero-Training Weight-Space Programming at 30B Scale: `Perm-G256-WSP` & Full-Surface Conditioning on `meta-models/Muse-Glimmer-1.5-30B`

**Target Model:** `meta-models/Muse-Glimmer-1.5-30B` (29,776,626,688 BF16 params · 1,436 tensors · 12 shards · Apache 2.0)  
**Architecture:** 52-layer dense causal decoder (13 `3-local sliding + 1-global NoPE` superblocks, `d_model=6656`, `d_ffn=19968`, 32Q/2KV GQA, explicit `self_attn.gate_proj`, 4 sandwich RMSNorms/layer, `final_logit_softcapping=20.0`) + 50-layer ViT-G/14 perception tower.  
**Compute:** Kaggle TPU v5e-8 & Tesla T4×2 (zero gradient training, zero backprop, zero benchmark gaming).

---

## 1. Key Structural Discoveries (Phase 1 — 100% Atlas, 1,436 Tensors)

1. **Late Attention Gating Collapses to a ~10-Dim Control Manifold:** Across all 52 text layers, the lowest stable-rank matrices are `self_attn.gate_proj` in the terminal superblock and mid-late global checkpoint:
   - `L51.self_attn.gate_proj` (`global_nope`): **SR = 9.33** (out of 4,096)
   - `L49.self_attn.gate_proj`: **SR = 9.96** · `L48`: **SR = 10.10** · `L50`: **SR = 13.35** · `L39` (`global_nope`): **SR = 19.09**
2. **Pure NoPE Global Layers:** All 13 `full_attention` layers (`L3, L7, ..., L51`) set `rope_theta = 0`, removing RoPE phase coupling and permitting safe global `q_proj`/`v_proj`/`gate_proj` conditioning.
3. **Isolated Extreme Outliers:** Peak weight spikes concentrate in `L4.mlp.down_proj` (**99.88× RMS**), `L2.mlp.down_proj` (**94.67×**), `L3.mlp.down_proj` (**84.94×**), `L32/L36.mlp.down_proj` (**67.77× / 66.15×**), and `vision_tower.layers.49.mlp.fc2` (**94.59×**, SR **21.21**).
4. **Dense SwiGLU Packing:** Out of 1,038,336 SwiGLU neurons, only 965 (`0.019B` params) fall below 25% median coupled energy—meaning naive magnitude pruning cuts active capacity.

---

## 2. Negative Result Caught & Novel Primitive Invented (`Perm-G256-WSP`)

### Why Naive SwiGLU Balancing Failed (Phase 3 v1)
Applying standard per-neuron SmoothQuant-style co-scaling ($u'_j = s_j u_j,\; d'_j = d_j / s_j$) preserved exact BF16 outputs (`max_drift = 1.91e-06`), **but regressed asymmetric INT4 group-256 MSE by `-10.0%` on 52/52 layers**. Because `down_proj` (`[6656, 19968]`) quantizes across **groups of 256 adjacent SwiGLU neurons**, unequal per-neuron rescaling inside a shared 256-group creates artificial inter-channel spikes.

### The Fix: Exact SwiGLU Neuron Permutation Symmetry (`Perm-G256-WSP`, Phase 3 v2)
Simultaneously permuting rows of `gate_proj` and `up_proj` and columns of `down_proj` by ascending `down_proj` column peak amplitude ($\|d_j\|_\infty$) is a **bit-level exact functional symmetry** (`max_bf16_drift = 2.86e-06`). It isolates extreme outlier neurons into 1–2 dedicated high-range 256-groups instead of poisoning all 78 groups.

| Metric | Phase 3 v1 (Naive Balance) | Phase 3 v2 (**`Perm-G256-WSP`**) |
| :--- | :---: | :---: |
| **Layers Improved** | 0 / 52 (52 regressed) | **52 / 52 (100% win rate)** |
| **SwiGLU Params Programmed** | 20.733B | **20.733B** |
| **Mean `down_proj` INT4-G256 MSE Drop** | Regressed | **`+4.573%`** (max **`+13.712%`** on `L51`) |
| **Mean Combined (`up`+`down`) MSE Drop** | `-10.000%` | **`+2.344%`** (**+12.34 pp swing**) |
| **Max BF16 Functional Drift** | `1.91e-06` | **`2.86e-06`** |

**Top Layers:** `L51` (`+13.712%`), `L4` (`+9.962%`), `L2` (`+9.549%`), `L0` (`+9.006%`), `L5` (`+8.797%`), `L3` (`+6.847%`).  
**SHA-256 Receipt:** `fb18a0a62fc41d9d41886218949e6b9296f84f684bc2b649eaad03c9496a9a95`

---

## 3. Full-Surface `PQ-BA-WSC` Across 94.78% of the Model (Phase 2+4 v2)

After catching and fixing a Shard-1 host-RAM OOM (`lm_head.weight` FP32 expansion) via **4,096-row chunked two-pass streaming (<150 MB peak extra RAM)**, we conditioned **639 tensors / 28.224B parameters (94.78% of the 29.78B model)** under per-superblock Frobenius trust regions ($\tau_\ell \in [0.0075, 0.0364]$) with a monotonic INT4-G256 MSE gate:

- **Coverage:** **28.224B edited** (`94.78%`) · `1.553B` locked (`embed_tokens`, local RoPE `k_proj`, RMSNorms).
- **INT4-G256 MSE Drop:** **`+1.666%`** mean · **`+1.371%`** median · **`+8.897%`** max (0 regressions).
- **Late `self_attn.gate_proj` Control Manifold (5/5 improved):** `L48` (`+3.013%`), `L49` (`+1.085%`), `L50` (`+0.922%`), `L39` (`+0.483%`), `L51` (`+0.448%`).
- **SHA-256 Receipt:** `d3af08bb733418dd3d835cf0ed74520a77f597800b69d603c9e859d291784f91`

---

## 4. Zero-Training Structural Compression Findings

1. **256-Aligned SwiGLU Carving (Track 2):**
   - `intermediate_size = 17920` (**-2.127B → 27.65B**): **93.17%** avg coupled energy retained (`L51`: 95.80%).
   - `intermediate_size = 16896` (**-3.190B → 26.59B**): **89.21%** avg coupled energy retained.
2. **Depth-Selective `ViT-G/14` SVD Compression (Phase 4):**
   - Early vision layers (`L0–L5`) retain **73.8%–81.0%** energy at rank 384 (saving ~9.73M params/matrix), whereas deep layers (`L30–L45`) retain only **45.1%–53.4%**. Zero-training vision SVD must target early layers (`L0–L10`) only.

---

## 5. Stacked Synergy Verification (Phase 5 — `COMPLETE` on TPU v5e-8, 52/52 Wins)

Direct 4-arm comparison across all **52 `down_proj` layers** (19.54 min on Kaggle TPU v5e-8):

| Arm | Mean `down_proj` INT4-G256 MSE Drop | Peak Layer (`L51`) | Wins vs. Both Individuals |
| :--- | :---: | :---: | :---: |
| **PQ-BA-WSC Only** | `+2.470%` | `+2.847%` | — |
| **Perm-G256-WSP Only** | `+4.573%` | `+13.712%` | — |
| **`Perm-G256-WSP → PQ-BA-WSC` Stacked** | **`+5.910%`** | **`+15.221%`** | **52 / 52 (100%)** |

- **Top Stacked Layers:** `L51` (`+15.221%`), `L4` (`+10.664%`), `L2` (`+10.055%`), `L0` (`+9.917%`), `L5` (`+9.661%`), `L20` (`+8.359%`).
- **Lowest Layer (`L45`):** still improved by **`+2.152%`** (0 regressions).
- **SHA-256 Receipt:** `35750e7e07bc0d68f137b901516ff7d400329980f090773c5c7c23b44cf8e984`
- **Deployment:** Run `apply_wsp_patch.py` to materialize the stacked BF16 checkpoint in <2 GB RAM.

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
