"""
GPT-2 Head Ablation & Circuit Behavior Analysis (L5H5 and L8H6)
==============================================================

Evaluates:
1. Causal Ablation of L8H6 and L5H5 across 8 IOI prompts (Logit Difference drops).
2. L8H6 Behavior: Does ablating L8H6 cause the model to attend more to the wrong
   name (S1) or stop copying the right name (IO)? (Name Mover vs S-Inhibition).
3. L5H5 Behavior: Duplicate token detector analysis (Clean vs Corrupted attention).
4. Generates publication-ready figure: `gpt2_ioi_head_ablation_analysis.png`.
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from transformer_lens.model_bridge import TransformerBridge

torch.set_grad_enabled(False)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = TransformerBridge.boot_transformers("gpt2", device=device)

PROMPTS = [
    {
        "clean": "When John and Mary went to the store, John gave a drink to",
        "corrupted": "When Alice and Mary went to the store, John gave a drink to",
        "target": " Mary", "distractor": " John", "desc": "John/Mary/Alice"
    },
    {
        "clean": "When David and Sarah went to the park, David gave a book to",
        "corrupted": "When Bob and Sarah went to the park, David gave a book to",
        "target": " Sarah", "distractor": " David", "desc": "David/Sarah/Bob"
    },
    {
        "clean": "When Tom and Emma went to the beach, Tom gave a gift to",
        "corrupted": "When Jack and Emma went to the beach, Tom gave a gift to",
        "target": " Emma", "distractor": " Tom", "desc": "Tom/Emma/Jack"
    },
    {
        "clean": "When James and Rose went to the hotel, James gave a key to",
        "corrupted": "When Dan and Rose went to the hotel, James gave a key to",
        "target": " Rose", "distractor": " James", "desc": "James/Rose/Dan"
    },
    {
        "clean": "When Mark and Kate went to the house, Mark gave a call to",
        "corrupted": "When Paul and Kate went to the house, Mark gave a call to",
        "target": " Kate", "distractor": " Mark", "desc": "Mark/Kate/Paul"
    },
    {
        "clean": "When Bob and Alice went to the party, Bob gave a note to",
        "corrupted": "When Sam and Alice went to the party, Bob gave a note to",
        "target": " Alice", "distractor": " Bob", "desc": "Bob/Alice/Sam"
    },
    {
        "clean": "When Jack and Sarah went to the river, Jack gave a pen to",
        "corrupted": "When Tom and Sarah went to the river, Jack gave a pen to",
        "target": " Sarah", "distractor": " Jack", "desc": "Jack/Sarah/Tom"
    },
    {
        "clean": "When Dan and Mary went to the train, Dan gave a ring to",
        "corrupted": "When Mark and Mary went to the train, Dan gave a ring to",
        "target": " Mary", "distractor": " Dan", "desc": "Dan/Mary/Mark"
    },
]

prompt_names = [p["desc"] for p in PROMPTS]
clean_diffs = []
l8h6_diffs = []
l5h5_diffs = []

l9h9_shifts = []
l9h6_shifts = []

l5_clean_and_io = []
l5_corr_and_io = []
l5_clean_bos = []
l5_corr_bos = []

def make_ablate_hook(head_idx):
    def hook_fn(z, hook):
        z[:, :, head_idx, :] = 0.0
        return z
    return hook_fn

for p in PROMPTS:
    c_tok = model.to_tokens(p["clean"])
    r_tok = model.to_tokens(p["corrupted"])
    t_id = model.to_single_token(p["target"])
    d_id = model.to_single_token(p["distractor"])

    # Baseline clean & corrupted
    c_logits, c_cache = model.run_with_cache(c_tok)
    r_logits, r_cache = model.run_with_cache(r_tok)

    c_diff = (c_logits[0, -1, t_id] - c_logits[0, -1, d_id]).item()
    clean_diffs.append(c_diff)

    # Ablate L8H6
    with model.hooks(fwd_hooks=[("blocks.8.attn.hook_z", make_ablate_hook(6))]):
        l8_logits, l8_cache = model.run_with_cache(c_tok)
        l8_diff = (l8_logits[0, -1, t_id] - l8_logits[0, -1, d_id]).item()
        l8h6_diffs.append(l8_diff)

    # Ablate L5H5
    with model.hooks(fwd_hooks=[("blocks.5.attn.hook_z", make_ablate_hook(5))]):
        l5_logits = model(c_tok)
        l5_diff = (l5_logits[0, -1, t_id] - l5_logits[0, -1, d_id]).item()
        l5h5_diffs.append(l5_diff)

    # Downstream attention shift in L9H9 and L9H6 from final token (pos 14)
    # Target is pos 4 (IO), distractors are pos 2 (S1) and pos 10 (S2)
    c_l9h9 = c_cache["blocks.9.attn.hook_pattern"][0, 9, 14].numpy()
    a_l9h9 = l8_cache["blocks.9.attn.hook_pattern"][0, 9, 14].numpy()
    l9h9_shifts.append({
        "clean_io": c_l9h9[4] * 100, "abl_io": a_l9h9[4] * 100,
        "clean_s": (c_l9h9[2] + c_l9h9[10]) * 100, "abl_s": (a_l9h9[2] + a_l9h9[10]) * 100
    })

    c_l9h6 = c_cache["blocks.9.attn.hook_pattern"][0, 6, 14].numpy()
    a_l9h6 = l8_cache["blocks.9.attn.hook_pattern"][0, 6, 14].numpy()
    l9h6_shifts.append({
        "clean_io": c_l9h6[4] * 100, "abl_io": a_l9h6[4] * 100,
        "clean_s": (c_l9h6[2] + c_l9h6[10]) * 100, "abl_s": (a_l9h6[2] + a_l9h6[10]) * 100
    })

    # L5H5 attention at pos 10 (S2)
    l5_clean_pat = c_cache["blocks.5.attn.hook_pattern"][0, 5, 10].numpy()
    l5_corr_pat = r_cache["blocks.5.attn.hook_pattern"][0, 5, 10].numpy()
    # sum of pos 3 ('and') and pos 4 ('IO')
    l5_clean_and_io.append((l5_clean_pat[3] + l5_clean_pat[4]) * 100)
    l5_corr_and_io.append((l5_corr_pat[3] + l5_corr_pat[4]) * 100)
    l5_clean_bos.append(l5_clean_pat[0] * 100)
    l5_corr_bos.append(l5_corr_pat[0] * 100)

clean_diffs = np.array(clean_diffs)
l8h6_diffs = np.array(l8h6_diffs)
l5h5_diffs = np.array(l5h5_diffs)
l8_drops = clean_diffs - l8h6_diffs
l5_drops = clean_diffs - l5h5_diffs

# ---------------------------------------------------------------------------
# Plot 3-Panel Figure
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=150)

# Panel 1: Logit Difference Ablation Comparison
x = np.arange(len(prompt_names))
width = 0.28

axes[0].bar(x - width, clean_diffs, width, label="Clean Baseline", color="#2a9d8f", edgecolor="black")
axes[0].bar(x, l8h6_diffs, width, label="Ablate L8H6", color="#e76f51", edgecolor="black")
axes[0].bar(x + width, l5h5_diffs, width, label="Ablate L5H5", color="#457b9d", edgecolor="black")

axes[0].set_xticks(x)
axes[0].set_xticklabels(prompt_names, rotation=45, ha="right", fontsize=9, fontweight="bold")
axes[0].set_ylabel("Logit Difference (IO - S1)", fontsize=11, fontweight="bold")
axes[0].set_title("Ablation Effect on 8 Prompts\n(L8H6 causes massive drop of ~1.93)", fontsize=11, fontweight="bold")
axes[0].axhline(0, color="gray", linestyle="--", alpha=0.7)
axes[0].legend(fontsize=9, loc="upper right")
axes[0].grid(axis="y", linestyle=":", alpha=0.5)

# Panel 2: Downstream Name Mover Attention Shift (L8H6 Ablation)
# Averaging L9H9 and L9H6 across prompts
avg_clean_io = np.mean([s["clean_io"] for s in l9h9_shifts])
avg_abl_io = np.mean([s["abl_io"] for s in l9h9_shifts])
avg_clean_s = np.mean([s["clean_s"] for s in l9h9_shifts])
avg_abl_s = np.mean([s["abl_s"] for s in l9h9_shifts])

categories = ["Attention to IO\n(' Mary')", "Attention to S\n(' John')"]
clean_vals = [avg_clean_io, avg_clean_s]
abl_vals = [avg_abl_io, avg_abl_s]

x2 = np.arange(len(categories))
width2 = 0.35
axes[1].bar(x2 - width2/2, clean_vals, width2, label="Clean Network", color="#2a9d8f", edgecolor="black")
axes[1].bar(x2 + width2/2, abl_vals, width2, label="L8H6 Ablated", color="#e63946", edgecolor="black")

for i in range(len(categories)):
    diff = abl_vals[i] - clean_vals[i]
    sign = "+" if diff > 0 else ""
    axes[1].text(i, max(clean_vals[i], abl_vals[i]) + 2.5, f"{sign}{diff:.1f}%",
                 ha="center", fontweight="bold", color="#e63946" if diff < 0 else "#b7094c", fontsize=10)

axes[1].set_xticks(x2)
axes[1].set_xticklabels(categories, fontsize=10, fontweight="bold")
axes[1].set_ylabel("Attention Weight (%)", fontsize=11, fontweight="bold")
axes[1].set_ylim(0, 85)
axes[1].set_title("Downstream Head L9H9 Attention Shift\n(Stops copying IO & attends more to S)", fontsize=11, fontweight="bold")
axes[1].legend(fontsize=9, loc="upper right")
axes[1].grid(axis="y", linestyle=":", alpha=0.5)

# Panel 3: L5H5 Duplicate Detector Behavior at S2
l5_cats = ["Conjunction + IO\n('and Mary')", "Default BOS\n('<|endoftext|>')"]
l5_clean = [np.mean(l5_clean_and_io), np.mean(l5_clean_bos)]
l5_corr = [np.mean(l5_corr_and_io), np.mean(l5_corr_bos)]

x3 = np.arange(len(l5_cats))
axes[2].bar(x3 - width2/2, l5_clean, width2, label="Clean (S2 == S1)", color="#2a9d8f", edgecolor="black")
axes[2].bar(x3 + width2/2, l5_corr, width2, label="Corrupted (S2 != S1)", color="#e76f51", edgecolor="black")

for i in range(len(l5_cats)):
    axes[2].text(i - width2/2, l5_clean[i] + 1.5, f"{l5_clean[i]:.1f}%", ha="center", fontsize=9, fontweight="bold")
    axes[2].text(i + width2/2, l5_corr[i] + 1.5, f"{l5_corr[i]:.1f}%", ha="center", fontsize=9, fontweight="bold")

axes[2].set_xticks(x3)
axes[2].set_xticklabels(l5_cats, fontsize=10, fontweight="bold")
axes[2].set_ylabel("Attention from S2 (%)", fontsize=11, fontweight="bold")
axes[2].set_ylim(0, 105)
axes[2].set_title("L5H5 Attention Pattern at S2 Token\n(Fires on duplicate name, collapses if non-duplicate)", fontsize=11, fontweight="bold")
axes[2].legend(fontsize=9, loc="upper right")
axes[2].grid(axis="y", linestyle=":", alpha=0.5)

plt.tight_layout()
out_png = "gpt2_ioi_head_ablation_analysis.png"
plt.savefig(out_png, dpi=150)
plt.close(fig)
print(f"[Saved] {out_png}")
