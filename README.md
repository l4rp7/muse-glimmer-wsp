# Muse-Glimmer-1.5-30B Zero-Training Weight-Space Programming (WSP) Bundle v1.0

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
