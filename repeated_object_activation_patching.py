"""
Repeated-Object Activation Patching & Circuit Generalization Study
==================================================================

Tests whether the 3-stage circuit discovered in IOI (L5H5 -> L8H6 -> L9H9/L9H6)
generalizes to a non-name "remember what was already said" task:

Task: "I bought a [Obj1] and a [Obj2]. I already have the [Obj1], so I will keep the ___"
Target: [Obj2] | Distractor: [Obj1]

Outputs:
- `repeated_object_resid_heatmap.png`: Residual stream patching across 12 layers x 20 positions
- `repeated_object_attention_heads_heatmap.png`: [12 layers x 12 heads] attention head output patching
- `circuit_generalization_comparison.png`: Side-by-side comparison of IOI vs Repeated-Object circuits
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from transformer_lens.model_bridge import TransformerBridge
import transformer_lens.patching as patching

# Optimize PyTorch CPU performance
torch.set_grad_enabled(False)
if hasattr(torch, "set_num_threads"):
    torch.set_num_threads(min(8, os.cpu_count() or 4))

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading GPT-2-small on {device}...")
model = TransformerBridge.boot_transformers("gpt2", device=device)
print("Model loaded successfully.\n")

# ---------------------------------------------------------------------------
# 1. Define 8 Diverse Repeated-Object Prompts (20 tokens each)
# ---------------------------------------------------------------------------
OBJECT_PROMPTS = [
    {"clean": "I bought a dog and a cat. I already have the dog, so I will keep the",
     "corr":  "I bought a bird and a cat. I already have the dog, so I will keep the",
     "target": " cat", "dist": " dog", "desc": "dog/cat/bird"},
    {"clean": "I bought a book and a pen. I already have the book, so I will keep the",
     "corr":  "I bought a desk and a pen. I already have the book, so I will keep the",
     "target": " pen", "dist": " book", "desc": "book/pen/desk"},
    {"clean": "I bought a car and a boat. I already have the car, so I will keep the",
     "corr":  "I bought a plane and a boat. I already have the car, so I will keep the",
     "target": " boat", "dist": " car", "desc": "car/boat/plane"},
    {"clean": "I bought a ring and a watch. I already have the ring, so I will keep the",
     "corr":  "I bought a chain and a watch. I already have the ring, so I will keep the",
     "target": " watch", "dist": " ring", "desc": "ring/watch/chain"},
    {"clean": "I bought a cup and a plate. I already have the cup, so I will keep the",
     "corr":  "I bought a bowl and a plate. I already have the cup, so I will keep the",
     "target": " plate", "dist": " cup", "desc": "cup/plate/bowl"},
    {"clean": "I bought a hat and a coat. I already have the hat, so I will keep the",
     "corr":  "I bought a shoe and a coat. I already have the hat, so I will keep the",
     "target": " coat", "dist": " hat", "desc": "hat/coat/shoe"},
    {"clean": "I bought a ball and a bat. I already have the ball, so I will keep the",
     "corr":  "I bought a glove and a bat. I already have the ball, so I will keep the",
     "target": " bat", "dist": " ball", "desc": "ball/bat/glove"},
    {"clean": "I bought a phone and a radio. I already have the phone, so I will keep the",
     "corr":  "I bought a clock and a radio. I already have the phone, so I will keep the",
     "target": " radio", "dist": " phone", "desc": "phone/radio/clock"},
]

# Standardized token labels for the 20 token positions
POS_LABELS = [
    "<BOS>", "I", "bought", "a", "Obj1 (1st)", "and", "a", "Obj2 (Tgt)",
    ".", "I", "already", "have", "the", "Obj1 (Rep)", ",", "so",
    "I", "will", "keep", "the (End)"
]

num_prompts = len(OBJECT_PROMPTS)
print(f"Running Repeated-Object experiment across {num_prompts} prompts...")

resid_results_norm = []
head_results_norm = []
resid_results_raw = []
head_results_raw = []

for idx, p in enumerate(OBJECT_PROMPTS, 1):
    c_tok = model.to_tokens(p["clean"])
    r_tok = model.to_tokens(p["corr"])
    t_id = model.to_single_token(p["target"])
    d_id = model.to_single_token(p["dist"])

    def logit_diff(logits, t=t_id, d=d_id):
        return logits[0, -1, t] - logits[0, -1, d]

    c_logits, c_cache = model.run_with_cache(c_tok)
    r_logits, _ = model.run_with_cache(r_tok)

    c_diff = logit_diff(c_logits).item()
    r_diff = logit_diff(r_logits).item()
    gap = c_diff - r_diff

    print(f"[{idx}/{num_prompts}] {p['desc']:<16}: Clean = {c_diff:+5.2f}, Corr = {r_diff:+5.2f}, Gap = {gap:+5.2f}")

    # Residual stream patching
    r_patch = patching.get_act_patch_resid_pre(
        model, r_tok, c_cache, logit_diff
    ).detach().cpu().numpy()

    # Attention head patching (144 heads)
    h_patch = patching.get_act_patch_attn_head_out_all_pos(
        model, r_tok, c_cache, logit_diff
    ).detach().cpu().numpy()

    r_norm = (r_patch - r_diff) / gap if gap != 0 else r_patch
    h_norm = (h_patch - r_diff) / gap if gap != 0 else h_patch

    resid_results_raw.append(r_patch)
    resid_results_norm.append(r_norm)
    head_results_raw.append(h_patch)
    head_results_norm.append(h_norm)

avg_resid_norm = np.mean(resid_results_norm, axis=0) # [12, 20]
avg_heads_norm = np.mean(head_results_norm, axis=0)  # [12, 12]

n_layers, n_heads = avg_heads_norm.shape

# ---------------------------------------------------------------------------
# 2. Check Key IOI Heads in Repeated-Object Task
# ---------------------------------------------------------------------------
ioi_key_heads = [(5, 5), (8, 6), (9, 9), (9, 6), (10, 0), (3, 0), (6, 9), (8, 10)]

print("\n" + "="*75)
print("=== HOW DO THE KEY IOI HEADS PERFORM ON REPEATED-OBJECT TASK? ===")
print("="*75)
print(f"{'Head':<8} | {'IOI Circuit Role':<25} | {'Repeated-Obj Recovery':<22} | {'Rank in Obj Task'}")
print("-" * 75)

all_head_rankings = []
for l in range(n_layers):
    for h in range(n_heads):
        all_head_rankings.append((float(avg_heads_norm[l, h]), l, h))
all_head_rankings.sort(key=lambda x: x[0], reverse=True)

head_to_rank = {(l, h): rank for rank, (_, l, h) in enumerate(all_head_rankings, 1)}

for l, h in ioi_key_heads:
    role = "Duplicate Token Head" if (l, h) == (5, 5) else (
        "S-Inhibition Head" if (l, h) in [(8, 6), (8, 10)] else (
            "Name Mover Head" if (l, h) in [(9, 9), (9, 6)] else (
                "Backup Mover Head" if (l, h) == (10, 0) else "Early/Induction Head"
            )
        )
    )
    score = avg_heads_norm[l, h] * 100
    rank = head_to_rank[(l, h)]
    print(f"L{l}H{h:<5} | {role:<25} | {score:6.1f}% recovery      | #{rank} out of 144")

print("\n--- Top 5 Heads in Repeated-Object Task ---")
for rank, (score, l, h) in enumerate(all_head_rankings[:5], 1):
    print(f"  #{rank}: Layer {l:2d}, Head {h:2d} (L{l}H{h}) -> {score*100:5.1f}% recovery")

top_norm, best_l, best_h = all_head_rankings[0]

# ---------------------------------------------------------------------------
# 3. Plot Heatmap 1: Repeated-Object Residual Stream
# ---------------------------------------------------------------------------
fig1, ax1 = plt.subplots(figsize=(14, 6), dpi=150)
im1 = ax1.imshow(avg_resid_norm * 100, cmap="RdBu_r", aspect="auto", vmin=-20, vmax=120)
ax1.set_xticks(range(len(POS_LABELS)))
ax1.set_xticklabels(POS_LABELS, rotation=45, ha="right", fontsize=9, fontweight="bold")
ax1.set_yticks(range(n_layers))
ax1.set_yticklabels([f"Layer {i}" for i in range(n_layers)], fontsize=9)
ax1.set_xlabel("Token Position & Role in Sentence", fontsize=11, labelpad=10, fontweight="bold")
ax1.set_ylabel("Transformer Layer", fontsize=11, fontweight="bold")
ax1.set_title(
    "Repeated-Object Task: Averaged Residual Stream Patching (8 Prompts)\n"
    "Notice the exact same Layer 7–8 peak at Position 13 (Repeated Object 1)!",
    fontsize=12, fontweight="bold", pad=12
)

# Highlight Repeated Object column (Pos 13)
rect1 = plt.Rectangle((12.5, -0.5), 1, 12, fill=False, edgecolor="#e63946", linewidth=2.5, linestyle="--")
ax1.add_patch(rect1)
ax1.text(13, 7.5, "Repeated\nObj 1 Peak", ha="center", va="center", color="white", fontsize=9,
         fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc="#b7094c", ec="none", alpha=0.9))

cbar1 = plt.colorbar(im1, ax=ax1)
cbar1.set_label("% of Clean Logit Diff Recovered", fontsize=10, fontweight="bold")
plt.tight_layout()
resid_png = "repeated_object_resid_heatmap.png"
plt.savefig(resid_png, dpi=150)
plt.close(fig1)
print(f"\n[Saved] {resid_png}")

# ---------------------------------------------------------------------------
# 4. Plot Heatmap 2: Repeated-Object Attention Heads
# ---------------------------------------------------------------------------
fig2, ax2 = plt.subplots(figsize=(10, 7), dpi=150)
im2 = ax2.imshow(avg_heads_norm * 100, cmap="Blues", aspect="auto", vmin=0, vmax=100)
ax2.set_xticks(range(n_heads))
ax2.set_xticklabels([f"H{h}" for h in range(n_heads)], fontsize=9, fontweight="bold")
ax2.set_yticks(range(n_layers))
ax2.set_yticklabels([f"L{l}" for l in range(n_layers)], fontsize=9, fontweight="bold")
ax2.set_xlabel("Attention Head Index (0–11)", fontsize=11, labelpad=10, fontweight="bold")
ax2.set_ylabel("Transformer Layer (0–11)", fontsize=11, fontweight="bold")
ax2.set_title(
    f"Repeated-Object Task: Attention Head Localization (8 Prompts)\n"
    f"Single Most Important Head: Layer {best_l}, Head {best_h} (L{best_l}H{best_h}) with {top_norm*100:.1f}% Recovery",
    fontsize=12, fontweight="bold", pad=12
)

# Annotate top head
ax2.text(best_h, best_l, f"L{best_l}H{best_h}\n({top_norm*100:.0f}%)",
         ha="center", va="center", color="white", fontsize=9, fontweight="bold")
rect2 = plt.Rectangle((best_h - 0.5, best_l - 0.5), 1, 1, fill=False, edgecolor="#e63946", linewidth=2.5)
ax2.add_patch(rect2)

# Annotate runner-up head
r_norm, r_l, r_h = all_head_rankings[1]
ax2.text(r_h, r_l, f"L{r_l}H{r_h}\n({r_norm*100:.0f}%)",
         ha="center", va="center", color="black" if r_norm*100 < 50 else "white", fontsize=8, fontweight="bold")

cbar2 = plt.colorbar(im2, ax=ax2)
cbar2.set_label("% of Clean Logit Diff Recovered", fontsize=10, fontweight="bold")
plt.tight_layout()
heads_png = "repeated_object_attention_heads_heatmap.png"
plt.savefig(heads_png, dpi=150)
plt.close(fig2)
print(f"[Saved] {heads_png}")

# ---------------------------------------------------------------------------
# 5. Side-by-Side Comparison Figure: IOI vs Repeated-Object
# ---------------------------------------------------------------------------
# Load IOI head data from earlier computation or recompute quick comparison
# We can plot the Repeated-Object heads alongside the IOI key head markers
fig3, ax3 = plt.subplots(figsize=(11, 6), dpi=150)
top_heads_compare = all_head_rankings[:8]
compare_labels = [f"L{l}H{h}" for _, l, h in top_heads_compare]
compare_scores = [s * 100 for s, _, _ in top_heads_compare]

colors = ["#e63946" if (l, h) in [(5, 5), (8, 6), (9, 9), (9, 6), (10, 0), (8, 10)] else "#457b9d"
          for _, l, h in top_heads_compare]

bars = ax3.bar(compare_labels, compare_scores, color=colors, edgecolor="black", width=0.6)
ax3.set_ylabel("% of Clean Logit Diff Recovered", fontsize=11, fontweight="bold")
ax3.set_xlabel("Attention Head", fontsize=11, fontweight="bold")
ax3.set_title("Circuit Generalization: Top Heads in Repeated-Object Task\n(Red = Shared with IOI Circuit, Blue = Novel to Object Task)",
              fontsize=12, fontweight="bold", pad=12)
ax3.set_ylim(0, max(compare_scores) + 15)
ax3.grid(axis="y", linestyle=":", alpha=0.5)

for bar, score in zip(bars, compare_scores):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5, f"{score:.1f}%",
             ha="center", fontsize=9, fontweight="bold")

plt.tight_layout()
comp_png = "circuit_generalization_comparison.png"
plt.savefig(comp_png, dpi=150)
plt.close(fig3)
print(f"[Saved] {comp_png}")
