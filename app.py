import os
import sys
import json
import types
from importlib.abc import MetaPathFinder, Loader
from importlib.machinery import ModuleSpec

# Intercept datasets package to bypass Windows Application Control blocking _dataset.pyd / _parquet.pyd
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

import torch
from flask import Flask, request, jsonify, render_template
from transformer_lens.model_bridge import TransformerBridge
from validation import validate_sentence, validate_steering_scale

# Optimize PyTorch CPU performance
torch.set_grad_enabled(False)
if hasattr(torch, "set_num_threads"):
    torch.set_num_threads(min(8, os.cpu_count() or 4))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024


@app.after_request
def apply_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response

print("=" * 60)
print("Initializing GPT-2 Live Circuit Web App...")
print("=" * 60)

# 1. Load model once at startup
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading GPT-2-small on {device}...")
model = TransformerBridge.boot_transformers("gpt2", device=device)
print("Model loaded successfully into memory.")

# 2. Verify cache keys dynamically on startup
_, test_cache = model.run_with_cache("startup check")
l5_pat_key = "blocks.5.attn.hook_pattern"
l8_pat_key = "blocks.8.attn.hook_pattern"
l5_z_key = "blocks.5.attn.hook_z"
l8_z_key = "blocks.8.attn.hook_z"

assert l5_pat_key in test_cache, f"Missing expected key: {l5_pat_key}"
assert l8_pat_key in test_cache, f"Missing expected key: {l8_pat_key}"
assert l5_z_key in test_cache, f"Missing expected key: {l5_z_key}"
assert l8_z_key in test_cache, f"Missing expected key: {l8_z_key}"
print(f"Hook keys verified: {l5_pat_key} and {l5_z_key} confirmed active.\n")


def analyze_sentence_live(sentence: str):
    """
    Live mechanistic circuit analysis for any user-submitted sentence.
    """
    if not sentence or not sentence.strip():
        return {"error": "Please provide a non-empty sentence."}

    # Tokenize input
    tokens = model.to_tokens(sentence)  # [1, seq_len]
    token_list = tokens[0].tolist()
    token_strs = [model.to_string(t) for t in token_list]
    seq_len = len(token_list)

    # Detect repeated tokens (excluding BOS at position 0)
    token_positions = {}
    for pos, tid in enumerate(token_list):
        if pos == 0:
            continue
        if tid not in token_positions:
            token_positions[tid] = []
        token_positions[tid].append(pos)

    repeats = {tid: pos_list for tid, pos_list in token_positions.items() if len(pos_list) >= 2}

    # 1. Run model once with cache (Clean Run)
    clean_logits, cache = model.run_with_cache(tokens)
    clean_final_logits = clean_logits[0, -1]
    probs = torch.softmax(clean_final_logits, dim=-1)
    top5 = torch.topk(clean_final_logits, 5)

    top_predictions = []
    for i in range(5):
        tid = top5.indices[i].item()
        top_predictions.append({
            "token": model.to_string(tid),
            "token_id": tid,
            "prob": round(float(probs[tid].item()) * 100, 2),  # percentage
            "logit": round(float(clean_final_logits[tid].item()), 3)
        })

    # Case A: No repeated tokens found
    if not repeats or seq_len <= 2:
        return {
            "sentence": sentence,
            "tokens": token_strs,
            "token_ids": token_list,
            "seq_len": seq_len,
            "no_repeat_detected": True,
            "s1_pos": None,
            "s2_pos": None,
            "repeated_token_str": None,
            "l5h5_attn": None,
            "l8h6_attn": None,
            "l5h5_ablation_drop": None,
            "l8h6_ablation_drop": None,
            "top_token": top_predictions[0]["token"],
            "top_predictions": top_predictions
        }

    # Choose best duplicate: prioritize non-stopwords, then alphanumeric, then distance
    STOPWORDS = {"to", "the", "a", "an", "and", "or", "in", "on", "at", "of", "for", "with", "by", "is", "it", "so", "that", "this", "be", "was", "were", ",", ".", ";", "!", "?"}

    best_tid = None
    best_positions = None
    best_priority = -1

    for tid, pos_list in repeats.items():
        raw_str = model.to_string(tid).strip()
        tok_lower = raw_str.lower()
        is_alnum = any(c.isalnum() for c in raw_str)
        is_stop = tok_lower in STOPWORDS

        # Priority score:
        # 3: alphanumeric content word (e.g. "John", "cat", "apple")
        # 2: alphanumeric stopword (e.g. "to", "the")
        # 1: punctuation
        if is_alnum and not is_stop:
            priority = 3
        elif is_alnum:
            priority = 2
        else:
            priority = 1

        if priority > best_priority:
            best_priority = priority
            best_tid = tid
            best_positions = pos_list
        elif priority == best_priority:
            # If same priority, choose the one with longer span (earlier S1) or larger repeat
            span = pos_list[-1] - pos_list[0]
            curr_best_span = best_positions[-1] - best_positions[0]
            if span > curr_best_span or pos_list[-1] > best_positions[-1]:
                best_tid = tid
                best_positions = pos_list

    s1 = best_positions[0]
    s2 = best_positions[-1]
    rep_str = model.to_string(best_tid)

    # Attention weights straight from real cache:
    # L5H5: Query at S2, Key at S1
    l5h5_pat = cache[l5_pat_key][0, 5]  # [seq_len, seq_len]
    l5h5_attn = float(l5h5_pat[s2, s1].item())

    # L8H6: Query at final token (-1), Key at S2
    l8h6_pat = cache[l8_pat_key][0, 6]  # [seq_len, seq_len]
    l8h6_attn = float(l8h6_pat[-1, s2].item())

    # Live causal ablation:
    # Zero out L5H5 output via hook_z at head 5 slice
    top_token_id = top5.indices[0].item()
    clean_top_logit = clean_final_logits[top_token_id].item()

    def ablate_l5h5(z, hook):
        z[:, :, 5, :] = 0.0
        return z

    l5_abl_logits = model.run_with_hooks(
        tokens,
        fwd_hooks=[(l5_z_key, ablate_l5h5)]
    )
    l5_drop = float(clean_top_logit - l5_abl_logits[0, -1, top_token_id].item())

    # Zero out L8H6 output via hook_z at head 6 slice
    def ablate_l8h6(z, hook):
        z[:, :, 6, :] = 0.0
        return z

    l8_abl_logits = model.run_with_hooks(
        tokens,
        fwd_hooks=[(l8_z_key, ablate_l8h6)]
    )
    l8_drop = float(clean_top_logit - l8_abl_logits[0, -1, top_token_id].item())

    return {
        "sentence": sentence,
        "tokens": token_strs,
        "token_ids": token_list,
        "seq_len": seq_len,
        "no_repeat_detected": False,
        "s1_pos": s1,
        "s2_pos": s2,
        "repeated_token_str": rep_str,
        "l5h5_attn": round(l5h5_attn, 4),
        "l8h6_attn": round(l8h6_attn, 4),
        "l5h5_ablation_drop": round(l5_drop, 3),
        "l8h6_ablation_drop": round(l8_drop, 3),
        "l5h5_matrix": [[round(float(val), 4) for val in row] for row in cache[l5_pat_key][0, 5].tolist()],
        "l8h6_matrix": [[round(float(val), 4) for val in row] for row in cache[l8_pat_key][0, 6].tolist()],
        "top_token": top_predictions[0]["token"],
        "top_predictions": top_predictions
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json(force=True, silent=True) or {}
    sentence, err = validate_sentence(data.get("sentence", ""))
    if err or sentence is None:
        return jsonify({"error": err or "Empty sentence provided"}), 400

    result = analyze_sentence_live(sentence)
    return jsonify(result)


@app.route("/steer", methods=["POST"])
def steer():
    """
    Live circuit steering: artificially scale or clamp L5H5 and L8H6 during inference.
    """
    data = request.get_json(force=True, silent=True) or {}
    sentence, err = validate_sentence(data.get("sentence", ""))
    if err or sentence is None:
        return jsonify({"error": err or "Empty sentence provided"}), 400

    l5_scale, l5_err = validate_steering_scale(data.get("l5h5_scale", 1.0))
    l8_scale, l8_err = validate_steering_scale(data.get("l8h6_scale", 1.0))
    if l5_err or l8_err or l5_scale is None or l8_scale is None:
        return jsonify({"error": l5_err or l8_err or "Invalid steering scale"}), 400

    tokens = model.to_tokens(sentence)

    def steer_l5(z, hook):
        z[:, :, 5, :] *= l5_scale
        return z

    def steer_l8(z, hook):
        z[:, :, 6, :] *= l8_scale
        return z

    steered_logits = model.run_with_hooks(
        tokens,
        fwd_hooks=[
            (l5_z_key, steer_l5),
            (l8_z_key, steer_l8),
        ]
    )
    final_logits = steered_logits[0, -1]
    probs = torch.softmax(final_logits, dim=-1)
    top5 = torch.topk(final_logits, 5)

    steered_predictions = []
    for i in range(5):
        tid = top5.indices[i].item()
        steered_predictions.append({
            "token": model.to_string(tid),
            "token_id": tid,
            "prob": round(float(probs[tid].item()) * 100, 2),
            "logit": round(float(final_logits[tid].item()), 3)
        })

    # Steering mode description
    mode_desc = "Normal Baseline"
    if l8_scale == 0.0:
        mode_desc = "Full Amnesia Mode (0.0x Inhibition): Model cannot suppress repeated tokens"
    elif l8_scale < 0.8:
        mode_desc = f"Weakened Inhibition ({l8_scale:.1f}x): Reduced suppression of duplicate"
    elif l8_scale > 1.2:
        mode_desc = f"Hyper-Inhibition Mode ({l8_scale:.1f}x): Aggressive suppression of duplicate"

    return jsonify({
        "sentence": sentence,
        "l5h5_scale": l5_scale,
        "l8h6_scale": l8_scale,
        "mode_desc": mode_desc,
        "steered_top_token": steered_predictions[0]["token"],
        "steered_predictions": steered_predictions
    })


if __name__ == "__main__":
    print("Starting Flask server on http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)

