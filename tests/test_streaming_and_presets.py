import importlib
import importlib.util
import io
import sys
import types
import unittest
from unittest.mock import patch
from PIL import Image
import torch

from data.advanced_datasets import ConstantLengthDataset
from data.collators import VQACollator
from data.datasets import VQADataset
from data.processors import get_image_processor, get_tokenizer
from models.config import PRESET_NAMES, VLMConfig, get_preset_configs
from models.vision_language_model import VisionLanguageModel


class _FakeIterableDataset:
    def __init__(self, items, fail_at=None):
        self._items = items
        self._fail_at = fail_at
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        for idx, item in enumerate(self._items):
            if self._fail_at is not None and idx == self._fail_at:
                raise RuntimeError("Simulated streaming error")
            yield item


class TestPresetsAndStreaming(unittest.TestCase):
    def test_all_presets_are_valid(self):
        for name in PRESET_NAMES:
            vlm_cfg, train_cfg = get_preset_configs(name)
            self.assertIsInstance(vlm_cfg, VLMConfig)
            self.assertTrue(train_cfg.stream_dataset)
            self.assertTrue(train_cfg.eval_in_epochs)
            self.assertTrue(train_cfg.use_lmms_eval)
            self.assertTrue(bool(train_cfg.lmms_eval_tasks))
            # Check pixel shuffle math: (vit_img_size / vit_patch_size / mp_pixel_shuffle_factor)^2 == mp_image_token_length
            patches_per_side = vlm_cfg.vit_img_size // vlm_cfg.vit_patch_size
            self.assertEqual(patches_per_side % vlm_cfg.mp_pixel_shuffle_factor, 0)
            expected_tokens = (patches_per_side // vlm_cfg.mp_pixel_shuffle_factor) ** 2
            self.assertEqual(vlm_cfg.mp_image_token_length, expected_tokens)
            if name == "cauldron_222m_6h":
                self.assertEqual(train_cfg.exclude_dataset_names, ("clevr_math", "okvqa"))

        with self.assertRaises(ValueError):
            get_preset_configs("nonexistent_preset")

    def test_parse_eval_args_ignores_train_cli_argv_when_passed_empty_list(self):
        stubs = {}
        if importlib.util.find_spec("accelerate") is None:
            accel = types.ModuleType("accelerate")
            accel.Accelerator = object
            accel_utils = types.ModuleType("accelerate.utils")
            accel_utils.InitProcessGroupKwargs = object
            stubs["accelerate"] = accel
            stubs["accelerate.utils"] = accel_utils
        if importlib.util.find_spec("loguru") is None:
            loguru = types.ModuleType("loguru")
            loguru.logger = object()
            stubs["loguru"] = loguru
        if importlib.util.find_spec("lmms_eval") is None:
            lmms_eval = types.ModuleType("lmms_eval")
            evaluator = types.ModuleType("lmms_eval.evaluator")
            evaluator.request_caching_arg_to_dict = lambda *a, **kw: {}
            utils = types.ModuleType("lmms_eval.utils")
            utils.handle_non_serializable = lambda x: x
            utils.make_table = lambda *a, **kw: ""
            utils.simple_parse_args_string = lambda *a, **kw: {}
            api = types.ModuleType("lmms_eval.api")
            api_reg = types.ModuleType("lmms_eval.api.registry")
            api_reg.ALL_TASKS = []
            api_model = types.ModuleType("lmms_eval.api.model")
            api_model.lmms = object
            api_inst = types.ModuleType("lmms_eval.api.instance")
            api_inst.Instance = object
            loggers = types.ModuleType("lmms_eval.loggers")
            loggers.EvaluationTracker = object
            loggers.WandbLogger = object
            tasks = types.ModuleType("lmms_eval.tasks")
            tasks.TaskManager = object
            lmms_eval.evaluator = evaluator
            lmms_eval.utils = utils
            stubs.update(
                {
                    "lmms_eval": lmms_eval,
                    "lmms_eval.evaluator": evaluator,
                    "lmms_eval.utils": utils,
                    "lmms_eval.api": api,
                    "lmms_eval.api.registry": api_reg,
                    "lmms_eval.api.model": api_model,
                    "lmms_eval.api.instance": api_inst,
                    "lmms_eval.loggers": loggers,
                    "lmms_eval.tasks": tasks,
                }
            )

        with patch.dict(sys.modules, stubs):
            evaluation = importlib.import_module("evaluation")
            with patch.object(sys, "argv", ["train.py", "--preset", "cauldron_222m_6h"]):
                eval_args = evaluation.parse_eval_args([])
                self.assertEqual(eval_args.model, "hf")
                self.assertIsNone(eval_args.tasks)
                self.assertEqual(eval_args.batch_size, 128)
                self.assertIsNone(eval_args.limit)
                with self.assertRaises(SystemExit):
                    evaluation.parse_eval_args()
            if stubs:
                sys.modules.pop("evaluation", None)
                sys.modules.pop("eval.lmms_eval_wrapper", None)

    def test_sdpa_forward_backward_with_padding_mask(self):
        """Regression test: SDPA must work with attention_mask (left-padded + packed) without RuntimeError or NaNs."""
        cfg = VLMConfig(
            vit_model_type="testing",
            vit_patch_size=16,
            vit_hidden_dim=48,
            vit_inter_dim=96,
            vit_n_heads=3,
            vit_n_blocks=1,
            vit_img_size=32,
            vit_dropout=0.0,
            lm_model_type="testing",
            lm_hidden_dim=64,
            lm_inter_dim=128,
            lm_rms_eps=1e-5,
            lm_re_base=10000.0,
            lm_max_position_embeddings=256,
            lm_attn_scaling=1.0,
            lm_base_vocab_size=49152,
            extra_token_amount=66,
            lm_vocab_size=49152 + 66,
            lm_n_heads=4,
            lm_n_kv_heads=2,
            lm_dropout=0.0,
            lm_n_blocks=2,
            lm_use_tokens=False,
            lm_tie_weights=True,
            mp_pixel_shuffle_factor=2,
            mp_image_token_length=1,
            max_img_size=32,
        )
        model = VisionLanguageModel(cfg, load_backbone=False)
        model.train()

        B, T = 2, 16
        img_tok_id = model.tokenizer.image_token_id
        input_ids = torch.randint(10, 100, (B, T))
        input_ids[:, 4] = img_tok_id  # 1 image token per sample

        # Left-pad first 3 tokens of sample 0, and put a separator pad token at pos 10
        attention_mask = torch.ones((B, T), dtype=torch.long)
        attention_mask[0, :3] = 0
        attention_mask[0, 10] = 0

        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        labels[:, :6] = -100

        images = [
            [torch.randn(1, 3, 32, 32)],
            [torch.randn(1, 3, 32, 32)],
        ]

        logits, loss = model(input_ids, images, attention_mask=attention_mask, targets=labels)
        self.assertEqual(logits.shape, (B, T, cfg.lm_vocab_size))
        self.assertTrue(torch.isfinite(loss), f"Loss is not finite: {loss}")
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad in {name}")

    def test_vqa_dataset_handles_finevision_edge_cases(self):
        vlm_cfg, _ = get_preset_configs("cauldron_222m_6h")
        tokenizer = get_tokenizer(
            vlm_cfg.lm_tokenizer, vlm_cfg.vlm_extra_tokens, vlm_cfg.lm_chat_template
        )
        image_processor = get_image_processor(
            vlm_cfg.max_img_size, vlm_cfg.vit_img_size, vlm_cfg.resize_to_max_side_len
        )

        img = Image.new("RGB", (64, 64), color=(128, 64, 32))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        png_bytes = buf.getvalue()

        items = [
            # Standard image + ratings (FineVision / FineVisionMax)
            {
                "images": [img],
                "texts": [{"user": "What color?", "assistant": "Brown."}],
                "source": "aokvqa",
                "relevance_ratings": [5],
                "visual_dependency_ratings": [5],
                "image_correspondence_ratings": [4],
                "formatting_ratings": [5],
            },
            # Text-only row (FineVisionMax text_openorca style: empty images + None ratings)
            {
                "images": [],
                "texts": [{"user": "2 + 2?", "assistant": "4"}],
                "source": "text_openorca",
                "relevance_ratings": [5],
                "visual_dependency_ratings": None,
                "image_correspondence_ratings": None,
                "formatting_ratings": [5],
            },
            # Corrupt image should be skipped cleanly (returns None) instead of crashing
            {
                "images": [{"bytes": b"not-a-valid-image"}],
                "texts": [{"user": "Hi", "assistant": "Hello"}],
                "source": "bad_source",
            },
            # Unembedded HF datasets Image(decode=False) row with stale /fsx/m4 path -> skipped cleanly
            {
                "images": [
                    {
                        "bytes": None,
                        "path": "/fsx/m4/nonexistent/COCO_train2014_000000427152.jpg",
                    }
                ],
                "texts": [{"user": "Broken path?", "assistant": "Skip."}],
                "source": "okvqa",
            },
            # Embedded bytes with unreachable path -> decodes from bytes cleanly
            {
                "images": [{"bytes": png_bytes, "path": "/fsx/m4/ignored.png"}],
                "texts": [{"user": "Embedded bytes?", "assistant": "Works."}],
                "source": "cocoqa",
            },
        ]

        ds = VQADataset(items, tokenizer, image_processor, vlm_cfg.mp_image_token_length)
        s0 = ds[0]
        self.assertIsNotNone(s0)
        self.assertEqual(len(s0["images"]), 1)
        self.assertEqual(
            (s0["input_ids"] == tokenizer.image_token_id).sum().item(),
            vlm_cfg.mp_image_token_length,
        )

        s1 = ds[1]
        self.assertIsNotNone(s1)
        self.assertEqual(len(s1["images"]), 0)

        s2 = ds[2]
        self.assertIsNone(s2)

        s3 = ds[3]
        self.assertIsNone(s3)

        s4 = ds[4]
        self.assertIsNotNone(s4)
        self.assertEqual(len(s4["images"]), 1)

    def test_constant_length_dataset_skips_long_samples_and_handles_stream_errors(self):
        vlm_cfg, _ = get_preset_configs("cauldron_222m_6h")
        tokenizer = get_tokenizer(
            vlm_cfg.lm_tokenizer, vlm_cfg.vlm_extra_tokens, vlm_cfg.lm_chat_template
        )
        image_processor = get_image_processor(
            vlm_cfg.max_img_size, vlm_cfg.vit_img_size, vlm_cfg.resize_to_max_side_len
        )

        img = Image.new("RGB", (64, 64), color=(10, 20, 30))
        good_item = {
            "images": [img],
            "texts": [{"user": "Describe.", "assistant": "Dark square."}],
            "source": "test",
        }
        too_long_item = {
            "images": [img],
            "texts": [{"user": "Describe " + ("word " * 400), "assistant": "Long."}],
            "source": "test",
        }

        # Include a simulated transient streaming error at index 1; should be skipped cleanly
        raw = _FakeIterableDataset([good_item, good_item, too_long_item, good_item], fail_at=1)
        vqa = VQADataset(raw, tokenizer, image_processor, vlm_cfg.mp_image_token_length)
        packed = ConstantLengthDataset(
            vqa,
            infinite=False,
            max_sample_length=512,
            seq_length=256,
            num_of_sequences=2,
            queue_size=2,
            max_images_per_example=4,
            max_images_per_knapsack=8,
        )
        packed.set_epoch(3)
        self.assertEqual(raw.epoch, 3)

        outputs = list(packed)
        self.assertGreater(len(outputs), 0)
        for sample in outputs:
            self.assertLessEqual(len(sample["input_ids"]), 256)
            n_img_tokens = (sample["input_ids"] == tokenizer.image_token_id).sum().item()
            n_img_patches = sum(img_t.shape[0] for img_t in sample["images"])
            self.assertEqual(n_img_tokens, n_img_patches * vlm_cfg.mp_image_token_length)

        collator = VQACollator(tokenizer, 256)
        batch = collator(outputs[:1])
        self.assertEqual(batch["input_ids"].shape, (1, 256))


if __name__ == "__main__":
    unittest.main()
