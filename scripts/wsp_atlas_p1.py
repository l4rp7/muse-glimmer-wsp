import gc
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

# Ensure safetensors + numpy/torch are available
def ensure_pkg(pkg):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

ensure_pkg("safetensors")
ensure_pkg("numpy")
ensure_pkg("torch")

import numpy as np
import torch
from safetensors import safe_open

MODEL_ID = "meta-models/Muse-Glimmer-1.5-30B"
BASE_URL = f"https://huggingface.co/{MODEL_ID}/resolve/main"
OUT_DIR = Path("/kaggle/working")
TMP_SHARD = Path("/tmp/current_shard.safetensors")

torch.set_num_threads(min(16, os.cpu_count() or 4))

def download_file(url: str, dst: Path):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=600) as resp, open(dst, "wb") as f:
        while True:
            chunk = resp.read(16 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)

def fetch_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))

def randomized_top_svd(mat: torch.Tensor, k: int = 32, oversample: int = 8):
    """Fast randomized top-k singular values in FP32 without full SVD."""
    m, n = mat.shape
    r = min(k + oversample, m, n)
    if min(m, n) <= 64:
        s = torch.linalg.svdvals(mat)
        return s[:k].cpu().numpy()
    if m >= n:
        omega = torch.randn((n, r), dtype=torch.float32)
        y = mat @ omega
        q, _ = torch.linalg.qr(y, mode="reduced")
        b = q.T @ mat
        s = torch.linalg.svdvals(b)
    else:
        omega = torch.randn((m, r), dtype=torch.float32)
        y = mat.T @ omega
        q, _ = torch.linalg.qr(y, mode="reduced")
        b = mat @ q
        s = torch.linalg.svdvals(b)
    return s[:k].cpu().numpy()

def classify_tensor(name: str):
    if name.startswith("model.language_model.layers."):
        parts = name.split(".")
        layer_idx = int(parts[3])
        superblock = layer_idx // 4
        layer_kind = "global_nope" if (layer_idx % 4 == 3) else "local_sliding"
        sub = ".".join(parts[4:])
        return {"domain": "text_decoder", "layer": layer_idx, "superblock": superblock, "layer_kind": layer_kind, "sub": sub}
    if name.startswith("model.vision_tower.layers."):
        parts = name.split(".")
        layer_idx = int(parts[3])
        sub = ".".join(parts[4:])
        return {"domain": "vision_tower", "layer": layer_idx, "superblock": layer_idx // 4, "layer_kind": "vit_g14", "sub": sub}
    if "vision_adapter" in name or "vision_projection" in name or "vision_tower" in name:
        return {"domain": "vision_bridge", "layer": -1, "superblock": -1, "layer_kind": "bridge", "sub": name}
    return {"domain": "text_io", "layer": -1, "superblock": -1, "layer_kind": "io", "sub": name}

def main():
    t0 = time.time()
    print(f"[Phase 0+1] Starting Full 29.78B Weight Atlas for {MODEL_ID}")
    cfg = fetch_json(f"{BASE_URL}/config.json")
    idx = fetch_json(f"{BASE_URL}/model.safetensors.index.json")
    wmap = idx["weight_map"]

    shards = defaultdict(list)
    for tname, sname in wmap.items():
        shards[sname].append(tname)

    shard_names = sorted(shards.keys())
    print(f"Total tensors: {len(wmap)} across {len(shard_names)} shards | Total bytes: {idx.get('metadata', {}).get('total_size')}")

    atlas = {}
    mlp_neuron_norms = defaultdict(dict)  # layer -> {gate/up/down: np.ndarray}
    superblock_stats = defaultdict(lambda: {"params": 0, "frob_sq": 0.0, "stable_ranks": [], "outlier_ratios": []})
    total_params = 0

    for si, sname in enumerate(shard_names, 1):
        st = time.time()
        print(f"\n[{si}/{len(shard_names)}] Downloading {sname} ({len(shards[sname])} tensors)...")
        download_file(f"{BASE_URL}/{sname}", TMP_SHARD)
        dl_sec = time.time() - st
        print(f"  Downloaded in {dl_sec:.1f}s ({TMP_SHARD.stat().st_size / 1e9:.2f} GB). Indexing...")

        with safe_open(str(TMP_SHARD), framework="pt", device="cpu") as f:
            for tname in shards[sname]:
                meta = classify_tensor(tname)
                t = f.get_tensor(tname)
                shape = list(t.shape)
                numel = int(t.numel())
                total_params += numel
                t32 = t.float()

                frob = float(torch.linalg.vector_norm(t32).item())
                rms = frob / math.sqrt(max(1, numel))
                max_abs = float(t32.abs().max().item())
                outlier_ratio = max_abs / max(rms, 1e-12)
                mean_val = float(t32.mean().item())

                entry = {
                    **meta,
                    "shape": shape,
                    "numel": numel,
                    "frob": round(frob, 5),
                    "rms": round(rms, 6),
                    "mean": round(mean_val, 6),
                    "max_abs": round(max_abs, 5),
                    "outlier_ratio": round(outlier_ratio, 3),
                }

                # 2D spectral + neuron/head profiling
                if t32.ndim == 2 and min(shape) >= 16:
                    # Skip huge vocab matrices for full SVD; compute row-norm distribution instead
                    if "embed_tokens" in tname or "lm_head" in tname:
                        row_norms = torch.linalg.vector_norm(t32, dim=1).numpy()
                        entry["row_norm_quantiles"] = [round(float(x), 5) for x in np.quantile(row_norms, [0.01, 0.1, 0.5, 0.9, 0.99])]
                        s_top = randomized_top_svd(t32, k=16, oversample=4)
                    else:
                        s_top = randomized_top_svd(t32, k=32, oversample=8)

                    s1 = float(s_top[0])
                    s_last = float(s_top[-1])
                    stable_rank = (frob * frob) / max(s1 * s1, 1e-12)
                    top_energy_frac = float(np.sum(s_top ** 2)) / max(frob * frob, 1e-12)
                    entry["sigma1"] = round(s1, 5)
                    entry["sigma_k"] = round(s_last, 5)
                    entry["cond_1_k"] = round(s1 / max(s_last, 1e-12), 3)
                    entry["stable_rank"] = round(stable_rank, 2)
                    entry["top_k_energy_frac"] = round(top_energy_frac, 4)

                    # SwiGLU neuron norm profiles for zero-training carving
                    if meta["domain"] == "text_decoder" and meta["sub"] in ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
                        # gate/up: [19968, 6656] -> row norms; down: [6656, 19968] -> col norms
                        dim_reduce = 1 if shape[0] == 19968 else 0
                        n_norms = torch.linalg.vector_norm(t32, dim=dim_reduce).numpy()
                        key_short = meta["sub"].split(".")[1]
                        mlp_neuron_norms[meta["layer"]][key_short] = n_norms
                        med = float(np.median(n_norms))
                        entry["neuron_norm_q"] = [round(float(x), 5) for x in np.quantile(n_norms, [0.01, 0.05, 0.10, 0.25, 0.50, 0.90, 0.99])]
                        entry["low_energy_lt50pct_med"] = int(np.sum(n_norms < 0.5 * med))

                    # Attention per-head norm profiles
                    if meta["domain"] == "text_decoder" and meta["sub"] in ("self_attn.q_proj.weight", "self_attn.o_proj.weight", "self_attn.gate_proj.weight"):
                        if shape[0] == 4096:
                            h_norms = torch.linalg.vector_norm(t32.view(32, 128, -1), dim=(1, 2)).numpy()
                        elif shape[1] == 4096:
                            h_norms = torch.linalg.vector_norm(t32.view(-1, 32, 128), dim=(0, 2)).numpy()
                        else:
                            h_norms = None
                        if h_norms is not None:
                            entry["head_norm_min_med_max"] = [round(float(h_norms.min()), 4), round(float(np.median(h_norms)), 4), round(float(h_norms.max()), 4)]

                    if meta["domain"] == "text_decoder":
                        sb = superblock_stats[meta["superblock"]]
                        sb["params"] += numel
                        sb["frob_sq"] += frob * frob
                        sb["stable_ranks"].append(stable_rank)
                        sb["outlier_ratios"].append(outlier_ratio)

                atlas[tname] = entry
                del t, t32

        # Delete shard immediately to keep disk usage tiny
        if TMP_SHARD.exists():
            TMP_SHARD.unlink()
        gc.collect()
        print(f"  Shard {si} indexed & cleaned in {time.time() - st:.1f}s (cum params: {total_params:,})")

    # Compute coupled SwiGLU neuron carve scores: norm(gate)*norm(up)*norm(down)
    carve_summary = {"layers": {}, "totals": {}}
    total_neurons = 0
    carveable_10 = 0
    carveable_20 = 0
    carveable_30 = 0
    for lyr in sorted(mlp_neuron_norms.keys()):
        d = mlp_neuron_norms[lyr]
        if all(k in d for k in ("gate_proj", "up_proj", "down_proj")):
            score = d["gate_proj"] * d["up_proj"] * d["down_proj"]
            med = float(np.median(score))
            n = len(score)
            total_neurons += n
            c10 = int(np.sum(score < 0.25 * med))
            c20 = int(np.sum(score < 0.40 * med))
            c30 = int(np.sum(score < 0.55 * med))
            carveable_10 += c10
            carveable_20 += c20
            carveable_30 += c30
            carve_summary["layers"][str(lyr)] = {
                "layer_kind": "global_nope" if (lyr % 4 == 3) else "local_sliding",
                "median_coupled_energy": round(med, 6),
                "q05_q25_q50_q95": [round(float(x), 6) for x in np.quantile(score, [0.05, 0.25, 0.50, 0.95])],
                "lt_25pct_med": c10,
                "lt_40pct_med": c20,
                "lt_55pct_med": c30,
            }

    # Each carved SwiGLU neuron removes 3 * 6656 = 19,968 params
    carve_summary["totals"] = {
        "total_swiglu_neurons": total_neurons,
        "params_per_neuron": 3 * 6656,
        "conservative_carve_neurons_lt25pct": carveable_10,
        "conservative_carve_params_B": round((carveable_10 * 3 * 6656) / 1e9, 3),
        "moderate_carve_neurons_lt40pct": carveable_20,
        "moderate_carve_params_B": round((carveable_20 * 3 * 6656) / 1e9, 3),
        "aggressive_carve_neurons_lt55pct": carveable_30,
        "aggressive_carve_params_B": round((carveable_30 * 3 * 6656) / 1e9, 3),
    }

    # Superblock trust-region budgets (tau_l)
    sb_out = {}
    for sb_idx in sorted(superblock_stats.keys()):
        st = superblock_stats[sb_idx]
        mean_sr = float(np.mean(st["stable_ranks"]))
        max_out = float(np.max(st["outlier_ratios"]))
        # Tighter trust-region in early superblocks (0-2) and final (12); bolder in reasoning core (3-11)
        base_tau = 0.015 if sb_idx <= 2 else (0.020 if sb_idx == 12 else 0.035)
        tau = round(base_tau * min(1.2, max(0.5, 40.0 / max(max_out, 10.0))), 5)
        sb_out[f"superblock_{sb_idx:02d}_L{sb_idx*4:02d}_L{sb_idx*4+3:02d}"] = {
            "params_B": round(st["params"] / 1e9, 3),
            "mean_stable_rank": round(mean_sr, 2),
            "max_outlier_ratio": round(max_out, 2),
            "recommended_trust_region_tau": tau,
        }

    with open(OUT_DIR / "muse_glimmer_15_30b_weight_atlas.json", "w") as f:
        json.dump({"model_id": MODEL_ID, "total_params": total_params, "num_tensors": len(atlas), "tensors": atlas}, f)
    with open(OUT_DIR / "carve_budget_summary.json", "w") as f:
        json.dump(carve_summary, f, indent=2)
    with open(OUT_DIR / "superblock_trust_regions.json", "w") as f:
        json.dump(sb_out, f, indent=2)

    elapsed = time.time() - t0
    print(f"\n[DONE] Indexed {len(atlas)} tensors ({total_params:,} params) in {elapsed/60:.2f} min.")
    print("Carve summary:", json.dumps(carve_summary["totals"], indent=2))
    print("Superblock trust regions:", json.dumps(sb_out, indent=2))

if __name__ == "__main__":
    main()
