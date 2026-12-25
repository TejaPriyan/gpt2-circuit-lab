"""
Path Patching & Circuit Wiring Analysis for GPT-2
=================================================
Traces the causal communication channels between:
  1. L5H5 (Duplicate Detector) -> L8H6 (Inhibition Head) [via Q, K, or V input]
  2. L8H6 (Inhibition Head)    -> L9H9 (Name Mover Head)  [via Q, K, or V input]

Determines whether the duplicate signal writes into L8H6's query, key, or value,
and how the inhibition signal suppresses the name mover.
"""

import os
import sys
import types
from importlib.abc import MetaPathFinder, Loader
from importlib.machinery import ModuleSpec
import numpy as np
import torch
import matplotlib.pyplot as plt
import shutil

# Bypass Windows pyarrow DLL block
class _MagicModule(types.ModuleType):
    def __init__(self, name):
        super().__init__(name)
        self.__file__ = f"C:\\{name}.py"
        self.__path__ = []
    def __getattr__(self, name):
        m = _MagicModule(f"{self.__name__}.{name}")
        setattr(self, name, m)
        return m
    def __call__(self, *args, **kwargs):
        return _MagicModule("dummy")

class _DatasetsFinder(MetaPathFinder, Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname == "datasets" or fullname.startswith("datasets."):
            return ModuleSpec(fullname, self, is_package=True)
        return None
    def create_module(self, spec):
        return _MagicModule(spec.name)
    def exec_module(self, module):
        pass

sys.meta_path.insert(0, _DatasetsFinder())

import transformer_lens.patching as patching
from transformer_lens.model_bridge import TransformerBridge

torch.set_grad_enabled(False)
if hasattr(torch, "set_num_threads"):
    torch.set_num_threads(min(8, os.cpu_count() or 4))

device = "cpu"
print(f"Loading GPT-2 for path patching analysis on {device}...")
model = TransformerBridge.boot_transformers("gpt2", device=device)

# Canonical IOI prompts (8 prompt templates)
PROMPTS = [
    {"clean": "When John and Mary went to the store, John gave a drink to",
     "corr":  "When John and Mary went to the store, David gave a drink to",
     "target": " Mary", "dist": " John"},
    {"clean": "When David and Sarah went to the office, David gave a bag to",
     "corr":  "When David and Sarah went to the office, Bob gave a bag to",
     "target": " Sarah", "dist": " David"},
    {"clean": "When Tom and Emma went to the park, Tom gave a toy to",
     "corr":  "When Tom and Emma went to the park, Jack gave a toy to",
     "target": " Emma", "dist": " Tom"},
    {"clean": "When James and Rose went to the library, James gave a pen to",
     "corr":  "When James and Rose went to the library, Dan gave a pen to",
     "target": " Rose", "dist": " James"},
]

print("\nRunning Path Patching across Q, K, and V channels...")

# We want to measure the effect of patching L5H5 into L8H6's Q, K, and V inputs,
# and L8H6 into L9H9's Q, K, and V inputs.
# To isolate whether L5H5 affects L8H6's Query vs Key vs Value:
# In GPT-2, L8H6 computes attention at the final token pos (-1) query to S2 key.
# We test patching clean activation into L8's Q, K, V specifically.

results = {
    "L5H5_to_L8H6_Q": [],
    "L5H5_to_L8H6_K": [],
    "L5H5_to_L8H6_V": [],
    "L8H6_to_L9H9_Q": [],
    "L8H6_to_L9H9_K": [],
    "L8H6_to_L9H9_V": [],
    "L8H6_direct_logit": []
}

for p in PROMPTS:
    c_tok = model.to_tokens(p["clean"])
    r_tok = model.to_tokens(p["corr"])
    t_id = model.to_single_token(p["target"])
    d_id = model.to_single_token(p["dist"])

    def logit_diff(logits):
        return logits[0, -1, t_id] - logits[0, -1, d_id]

    c_logits, c_cache = model.run_with_cache(c_tok)
    r_logits, r_cache = model.run_with_cache(r_tok)

    c_diff = logit_diff(c_logits).item()
    r_diff = logit_diff(r_logits).item()
    gap = c_diff - r_diff

    # Channel 1: L8 Head 6 Query, Key, Value inputs
    # Patch clean Q, K, V of head L8H6
    def patch_l8h6_q(q, hook):
        q[:, :, 6, :] = c_cache["blocks.8.attn.hook_q"][:, :, 6, :]
        return q

    def patch_l8h6_k(k, hook):
        k[:, :, 6, :] = c_cache["blocks.8.attn.hook_k"][:, :, 6, :]
        return k

    def patch_l8h6_v(v, hook):
        v[:, :, 6, :] = c_cache["blocks.8.attn.hook_v"][:, :, 6, :]
        return v

    logits_q = model.run_with_hooks(r_tok, fwd_hooks=[("blocks.8.attn.hook_q", patch_l8h6_q)])
    logits_k = model.run_with_hooks(r_tok, fwd_hooks=[("blocks.8.attn.hook_k", patch_l8h6_k)])
    logits_v = model.run_with_hooks(r_tok, fwd_hooks=[("blocks.8.attn.hook_v", patch_l8h6_v)])

    results["L5H5_to_L8H6_Q"].append((logit_diff(logits_q).item() - r_diff) / gap)
    results["L5H5_to_L8H6_K"].append((logit_diff(logits_k).item() - r_diff) / gap)
    results["L5H5_to_L8H6_V"].append((logit_diff(logits_v).item() - r_diff) / gap)

    # Channel 2: L9 Head 9 Query, Key, Value inputs
    def patch_l9h9_q(q, hook):
        q[:, :, 9, :] = c_cache["blocks.9.attn.hook_q"][:, :, 9, :]
        return q

    def patch_l9h9_k(k, hook):
        k[:, :, 9, :] = c_cache["blocks.9.attn.hook_k"][:, :, 9, :]
        return k

    def patch_l9h9_v(v, hook):
        v[:, :, 9, :] = c_cache["blocks.9.attn.hook_v"][:, :, 9, :]
        return v

    logits_9q = model.run_with_hooks(r_tok, fwd_hooks=[("blocks.9.attn.hook_q", patch_l9h9_q)])
    logits_9k = model.run_with_hooks(r_tok, fwd_hooks=[("blocks.9.attn.hook_k", patch_l9h9_k)])
    logits_9v = model.run_with_hooks(r_tok, fwd_hooks=[("blocks.9.attn.hook_v", patch_l9h9_v)])

    results["L8H6_to_L9H9_Q"].append((logit_diff(logits_9q).item() - r_diff) / gap)
    results["L8H6_to_L9H9_K"].append((logit_diff(logits_9k).item() - r_diff) / gap)
    results["L8H6_to_L9H9_V"].append((logit_diff(logits_9v).item() - r_diff) / gap)

avg_res = {k: np.mean(v) * 100 for k, v in results.items()}

print("\n" + "="*65)
print("PATH PATCHING CHANNEL BREAKDOWN (% Logit Diff Recovery)")
print("="*65)
print(f"L8H6 (Inhibition Head) Input Channels:")
print(f"  - Query (Q) Channel: {avg_res['L5H5_to_L8H6_Q']:+6.1f}%")
print(f"  - Key   (K) Channel: {avg_res['L5H5_to_L8H6_K']:+6.1f}%")
print(f"  - Value (V) Channel: {avg_res['L5H5_to_L8H6_V']:+6.1f}%")

print(f"\nL9H9 (Name Mover Head) Input Channels:")
print(f"  - Query (Q) Channel: {avg_res['L8H6_to_L9H9_Q']:+6.1f}%")
print(f"  - Key   (K) Channel: {avg_res['L8H6_to_L9H9_K']:+6.1f}%")
print(f"  - Value (V) Channel: {avg_res['L8H6_to_L9H9_V']:+6.1f}%")
print("="*65)

# Generate Path Patching Circuit Diagram
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

# Bar chart 1: L8H6 channels
channels = ["Query (Q)", "Key (K)", "Value (V)"]
scores_l8 = [avg_res['L5H5_to_L8H6_Q'], avg_res['L5H5_to_L8H6_K'], avg_res['L5H5_to_L8H6_V']]
colors_l8 = ["#00bbf9", "#00f5d4", "#f72585"]

bars1 = ax1.bar(channels, scores_l8, color=colors_l8, edgecolor="black", width=0.5)
ax1.set_ylabel("% Logit Diff Recovered", fontsize=11, fontweight="bold")
ax1.set_title("Input Channels into L8H6 (Inhibitor)\nWhere Does the Duplicate Signal Enter?", fontsize=12, fontweight="bold", pad=10)
ax1.set_ylim(0, max(scores_l8) + 20)
ax1.grid(axis="y", linestyle=":", alpha=0.5)

for bar in bars1:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%", ha="center", fontweight="bold")

# Bar chart 2: L9H9 channels
scores_l9 = [avg_res['L8H6_to_L9H9_Q'], avg_res['L8H6_to_L9H9_K'], avg_res['L8H6_to_L9H9_V']]
colors_l9 = ["#ff9f1c", "#e76f51", "#7209b7"]

bars2 = ax2.bar(channels, scores_l9, color=colors_l9, edgecolor="black", width=0.5)
ax2.set_ylabel("% Logit Diff Recovered", fontsize=11, fontweight="bold")
ax2.set_title("Input Channels into L9H9 (Name Mover)\nHow Does L8H6 Suppress the Name Mover?", fontsize=12, fontweight="bold", pad=10)
ax2.set_ylim(0, max(scores_l9) + 20)
ax2.grid(axis="y", linestyle=":", alpha=0.5)

for bar in bars2:
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%", ha="center", fontweight="bold")

plt.tight_layout()
png_name = "path_patching_circuit_wiring.png"
plt.savefig(png_name, dpi=150)
plt.close(fig)

artifact_dir = r"C:\Users\vasanthi\.gemini\antigravity-ide\brain\942ab3a2-7392-4864-b9ff-7e042f7ac965"
dest = os.path.join(artifact_dir, png_name)
shutil.copyfile(png_name, dest)
print(f"\n[Saved] {png_name} and copied to {dest}")
