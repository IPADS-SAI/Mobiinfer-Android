#!/usr/bin/env python3
"""Independent validation of a Qwen4-35B-A3B GGUF against the HF safetensors checkpoint."""
import os, sys, json, collections, re
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open

REPO = Path(sys.argv[1]); GGUF = Path(sys.argv[2]); HF = Path(sys.argv[3])
sys.path.insert(0, str(REPO / "gguf-py"))
from gguf import GGUFReader

idx = json.load(open(HF / "model.safetensors.index.json")); wm = idx["weight_map"]
reader = GGUFReader(str(GGUF), "r")
g = {t.name: t for t in reader.tensors}
print("gguf:", GGUF.name, "arch:", reader.get_field("general.architecture").contents(), "tensors:", len(reader.tensors))
print("types:", dict(collections.Counter(t.tensor_type.name for t in reader.tensors)))

def hf_tensor(key):
    with safe_open(HF / wm[key], framework="pt") as f:
        return f.get_tensor(key).to(torch.float32).numpy()

def gg_data(name):
    return np.asarray(g[name].data)

fails = []
# ---- 1. expert tensors / layers ----
for fam in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
    n = sum(1 for k in g if k.endswith(fam + ".weight"))
    print(f"{fam}: {n} tensors")
# ---- 2. per-layer element invariant (PLE table becomes a global tensor; MTP -> last block) ----
hf_layers = collections.defaultdict(int)
mtp_elements = 0
n_trunk = 0
for k in wm:
    m = re.match(r"model\.language_model\.layers\.(\d+)\.", k)
    if m:
        n_trunk = max(n_trunk, int(m.group(1)) + 1)
        if "ple_embedding." in k: continue
        with safe_open(HF / wm[k], framework="pt") as f:
            hf_layers[int(m.group(1))] += int(np.prod(f.get_slice(k).get_shape()))
    elif k.startswith("mtp."):
        with safe_open(HF / wm[k], framework="pt") as f:
            mtp_elements += int(np.prod(f.get_slice(k).get_shape()))
hf_layers[n_trunk] = mtp_elements
n_layers = max(int(n[len("blk."):].split(".")[0]) for n in g if n.startswith("blk.")) + 1
print("hf trunk layers:", n_trunk, "gguf blocks:", n_layers)
for l in range(n_layers):
    gg = sum(int(np.prod(g[n].shape)) for n in g if n.startswith(f"blk.{l}."))
    if gg != hf_layers[l]:
        fails.append(f"layer {l}: hf={hf_layers[l]} gguf={gg}")
print("per-layer element invariant:", "PASS" if not fails else "FAIL " + str(fails[:3]))
# metadata
bc = reader.get_field("qwen4exp.block_count"); nx = reader.get_field("qwen4exp.nextn_predict_layers")
print("block_count:", bc.contents() if bc else None, "nextn_predict_layers:", nx.contents() if nx else None)
if not bc or int(bc.contents()) != n_layers: fails.append("block_count mismatch")
if nx is None or int(nx.contents()) != n_layers - n_trunk: fails.append("nextn_predict_layers mismatch")

# ---- 3. value spot checks ----
checks = 0
SKIP_VALUES = os.environ.get("SKIP_VALUES") == "1"

def cmp(tag, hf, gg_name, sl=None, tol=6e-5, rtol=5e-3):
    global checks
    if SKIP_VALUES:
        return
    got = gg_data(gg_name)
    if sl is not None: got = got[sl]
    hf = hf if sl is None else hf[sl]
    a = hf.astype(np.float32); b = got.astype(np.float32)
    if a.shape != b.shape:
        fails.append(f"{tag}: shape {a.shape} vs {b.shape}"); return
    d = np.abs(a - b)
    ok = bool(np.all(d <= tol + rtol * np.abs(a)))
    checks += 1
    if not ok: fails.append(f"{tag}: maxabs={d.max():.2e}")
    print(f"  {tag:44s} {'OK ' if ok else 'BAD'} maxabs={d.max():.2e} mean={d.mean():.2e}")

cmp("token_embd rows 0-3", hf_tensor("model.language_model.embed_tokens.weight")[:4], "token_embd.weight", sl=np.s_[:4])
cmp("lm_head rows 0-3", hf_tensor("lm_head.weight")[:4], "output.weight", sl=np.s_[:4])
cmp("blk.3 attn_q (full-attn)", hf_tensor("model.language_model.layers.3.self_attn.q_proj.weight"), "blk.3.attn_q.weight")
cmp("blk.0 hc_attn_norm", hf_tensor("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight") + 1.0, "blk.0.hc_attn_norm.weight")
gu = hf_tensor("model.language_model.layers.0.mlp.experts.gate_up_proj")
n_ff = gu.shape[-2] // 2
cmp("blk.0 experts gate (split)", gu[:, :n_ff, :], "blk.0.ffn_gate_exps.weight")
cmp("blk.0 experts up (split)", gu[:, n_ff:, :], "blk.0.ffn_up_exps.weight")
cmp("blk.0 experts down", hf_tensor("model.language_model.layers.0.mlp.experts.down_proj"), "blk.0.ffn_down_exps.weight")
sh0 = hf_tensor("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight")
cmp("PLE table rows of shard_0", sh0, "per_layer_token_embd.weight", sl=np.s_[: sh0.shape[0]])
if n_layers > n_trunk:
    mtp_l = n_trunk
    fc_e = hf_tensor("mtp.fc_embedding.weight"); fc_h = hf_tensor("mtp.fc_hidden.weight")
    cmp("MTP eh_proj (cat fc_emb|fc_hid)", np.concatenate([fc_e, fc_h], axis=1), f"blk.{mtp_l}.nextn.eh_proj.weight")
    mgu = hf_tensor("mtp.layers.0.mlp.experts.gate_up_proj"); n_ff2 = mgu.shape[-2] // 2
    cmp("MTP experts gate (split)", mgu[:, :n_ff2, :], f"blk.{mtp_l}.ffn_gate_exps.weight")
    cmp("MTP experts down", hf_tensor("mtp.layers.0.mlp.experts.down_proj"), f"blk.{mtp_l}.ffn_down_exps.weight")
    cmp("MTP hc_head_norm", hf_tensor("mtp.hyper_connection_mixer.hc_norm.weight") + 1.0, f"blk.{mtp_l}.nextn.hc_head_norm.weight")

print(f"value spot-checks: {checks} ran,", "PASS" if not fails else f"FAIL ({len(fails)})")
if fails:
    for f in fails[:10]: print("  !!", f)
print("RESULT:", "PASS" if not fails else "FAIL")
raise SystemExit(bool(fails))
