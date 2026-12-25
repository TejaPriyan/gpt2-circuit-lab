# GPT-2 Circuit Lab — IOI Mechanistic Interpretability

**Live Research Showcase & Plotly Dashboard:** [tejapriyan-gpt2-circuit-lab.vercel.app](https://tejapriyan-gpt2-circuit-lab.vercel.app/)

[![CI](https://github.com/TejaPriyan/gpt2-circuit-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/TejaPriyan/gpt2-circuit-lab/actions/workflows/ci.yml)

Mechanistic interpretability lab reverse-engineering the **Indirect Object Identification (IOI)** circuit (`L5H5 → L8H6 → L9H9`) in GPT-2-Small using TransformerLens, PyTorch, activation patching, zero-ablation knockouts, Q/K/V direct path patching, negative controls, cross-domain generalization, and a live Flask activation-steering console.

## Highlights

- **Multi-Prompt Activation Patching** (`gpt2_activation_patching.py`, `repeated_object_activation_patching.py`)
- **Q/K/V Direct Path Patching** (`run_path_patching.py`): Shows `L5H5 → L8H6` via Value channel (+27.5%) and `L8H6 → L9H9` via Query channel (+23.9%).
- **Ablation & Negative Controls** (`create_ablation_report.py`, `circuit_mechanics_research_report.md`)
- **Live Flask Circuit Analyzer & Steering UI** (`app.py`, `templates/index.html`): Real-time 2D attention heatmaps, causal ablation drops, and interactive `L5H5`/`L8H6` gain steering with bounded input validation.

## Quick Start

```bash
pip install -r requirements.txt
python app.py
# Open http://127.0.0.1:5000
```

## Run Tests & Build Static Showcase

```bash
python -m unittest discover -s tests -v
python scripts/build_site.py
```

## License

MIT © 2026 Teja Priyan
