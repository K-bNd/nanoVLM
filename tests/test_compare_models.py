import json
import os
import tempfile
import unittest

from safetensors.torch import save_model

from compare_models import (
    compare_models,
    extract_metrics,
    format_comparison_table,
    resolve_models,
)
from models.config import VLMConfig
from models.vision_language_model import VisionLanguageModel


class TestCompareModels(unittest.TestCase):
    def test_resolve_models_expands_baselines_and_deduplicates(self):
        resolved = resolve_models(
            ["K-bNd/nanoVLM-exp1", "lusxvr/nanoVLM-230M-8k"],
            baselines="all,custom/baseline",
        )
        self.assertEqual(
            resolved,
            [
                "K-bNd/nanoVLM-exp1",
                "lusxvr/nanoVLM-230M-8k",
                "lusxvr/nanoVLM-460M-8k",
                "custom/baseline",
            ],
        )

    def test_extract_metrics_and_format_table(self):
        eval_results = [
            {
                "results": {
                    "mmstar": {"average,none": 0.353, "alias": "mmstar"},
                    "ocrbench": {"ocrbench_accuracy,none": 0.41},
                }
            }
        ]
        metrics = extract_metrics(eval_results, tasks="mmstar")
        self.assertEqual(metrics, {"mmstar/average": 0.353})

        table = format_comparison_table(
            [
                {"model": "exp1", "metrics": {"mmstar/average": 0.353}, "status": "ok"},
                {"model": "base", "metrics": {}, "status": "error: boom"},
            ],
            ["mmstar/average"],
        )
        self.assertIn("exp1", table)
        self.assertIn("0.3530", table)
        self.assertIn("error: boom", table)

    def test_compare_models_runs_and_saves_outputs(self):
        calls = []

        def _fake_cli_evaluate(args):
            calls.append((args.model, args.tasks, args.batch_size, args.limit))
            score = 0.42 if "exp" in args.model else 0.35
            return [{"results": {"mmstar": {"average,none": score}}}]

        with tempfile.TemporaryDirectory() as tmpdir:
            rows = compare_models(
                model_ids=["user/exp1", "lusxvr/nanoVLM-230M-8k"],
                tasks="mmstar",
                batch_size=16,
                limit=50,
                device="cpu",
                output_dir=tmpdir,
                cli_evaluate_fn=_fake_cli_evaluate,
            )
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["metrics"]["mmstar/average"], 0.42)
            self.assertEqual(rows[1]["metrics"]["mmstar/average"], 0.35)
            self.assertEqual(
                calls,
                [
                    ("user/exp1", "mmstar", 16, 50),
                    ("lusxvr/nanoVLM-230M-8k", "mmstar", 16, 50),
                ],
            )
            files = os.listdir(tmpdir)
            self.assertTrue(any(f.endswith(".json") for f in files))
            self.assertTrue(any(f.endswith(".csv") for f in files))

    def test_from_pretrained_ignores_unknown_legacy_config_keys(self):
        cfg = VLMConfig(
            vit_model_type="testing",
            vit_patch_size=16,
            vit_hidden_dim=32,
            vit_inter_dim=64,
            vit_n_heads=2,
            vit_n_blocks=1,
            vit_img_size=32,
            lm_model_type="testing",
            lm_hidden_dim=32,
            lm_inter_dim=64,
            lm_n_heads=2,
            lm_n_kv_heads=1,
            lm_n_blocks=1,
            mp_pixel_shuffle_factor=2,
            mp_image_token_length=1,
            max_img_size=32,
        )
        model = VisionLanguageModel(cfg, load_backbone=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_pretrained(tmpdir)
            cfg_path = os.path.join(tmpdir, "config.json")
            with open(cfg_path, "r") as f:
                raw = json.load(f)
            raw["lm_eos_token_id"] = 2
            with open(cfg_path, "w") as f:
                json.dump(raw, f)
            save_model(model, os.path.join(tmpdir, "model.safetensors"))

            reloaded = VisionLanguageModel.from_pretrained(tmpdir)
            self.assertEqual(reloaded.cfg.vit_img_size, 32)


if __name__ == "__main__":
    unittest.main()
