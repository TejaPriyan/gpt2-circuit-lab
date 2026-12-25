import os
import py_compile
import unittest
from pathlib import Path

from validation import MAX_SENTENCE_LEN, MAX_STEER_SCALE, MIN_STEER_SCALE, validate_sentence, validate_steering_scale

ROOT = Path(__file__).resolve().parent.parent


class TestValidationAndIntegrity(unittest.TestCase):
    def test_valid_sentence(self):
        cleaned, err = validate_sentence("  When John and Mary went to the store, John gave a drink to  ")
        self.assertIsNone(err)
        self.assertEqual(cleaned, "When John and Mary went to the store, John gave a drink to")

    def test_empty_and_long_sentence_rejected(self):
        _, err_empty = validate_sentence("   ")
        self.assertIsNotNone(err_empty)
        _, err_long = validate_sentence("a" * (MAX_SENTENCE_LEN + 1))
        self.assertIsNotNone(err_long)

    def test_steering_scale_clamping_and_nan(self):
        val, err = validate_steering_scale("2.0")
        self.assertIsNone(err)
        self.assertEqual(val, 2.0)

        hi, err = validate_steering_scale(999)
        self.assertIsNone(err)
        self.assertEqual(hi, MAX_STEER_SCALE)

        lo, err = validate_steering_scale(-999)
        self.assertIsNone(err)
        self.assertEqual(lo, MIN_STEER_SCALE)

        _, err_nan = validate_steering_scale("nan")
        self.assertIsNotNone(err_nan)
        _, err_str = validate_steering_scale("invalid")
        self.assertIsNotNone(err_str)

    def test_python_scripts_compile(self):
        scripts = [
            "app.py",
            "validation.py",
            "gpt2_activation_patching.py",
            "create_ablation_report.py",
            "repeated_object_activation_patching.py",
            "run_path_patching.py",
            "scripts/build_site.py",
        ]
        for rel in scripts:
            py_compile.compile(str(ROOT / rel), doraise=True)

    def test_research_figures_present(self):
        expected = [
            "gpt2_ioi_attention_heads_heatmap.png",
            "gpt2_ioi_head_ablation_analysis.png",
            "gpt2_ioi_multi_prompt_resid_heatmap.png",
            "gpt2_ioi_patching_heatmap.png",
            "path_patching_circuit_wiring.png",
            "negative_control_validation.png",
            "circuit_generalization_comparison.png",
            "gpt2_ioi_interactive_dashboard.html",
        ]
        for name in expected:
            self.assertTrue(os.path.isfile(ROOT / name), f"Missing research artifact: {name}")


if __name__ == "__main__":
    unittest.main()
