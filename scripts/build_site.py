import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
DIST = ROOT / "dist"

ARTIFACTS = [
    "gpt2_ioi_attention_heads_heatmap.png",
    "gpt2_ioi_head_ablation_analysis.png",
    "gpt2_ioi_multi_prompt_resid_heatmap.png",
    "gpt2_ioi_patching_heatmap.png",
    "path_patching_circuit_wiring.png",
    "negative_control_validation.png",
    "circuit_generalization_comparison.png",
    "repeated_object_attention_heads_heatmap.png",
    "repeated_object_resid_heatmap.png",
    "gpt2_ioi_interactive_dashboard.html",
]


def main() -> None:
    if DIST.exists():
        shutil.rmtree(DIST)
    shutil.copytree(SITE, DIST)
    figures_dir = DIST / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    for name in ARTIFACTS:
        src = ROOT / name
        if src.is_file():
            shutil.copy2(src, figures_dir / name)
    print(f"Built static research showcase into {DIST}")


if __name__ == "__main__":
    main()
