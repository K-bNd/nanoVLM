import argparse
import contextlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import time
from dataclasses import asdict
from datetime import timedelta
from statistics import mean

import numpy
import torch
import torch.distributed as dist
import torch.optim as optim
from datasets import (
    Image as HFImage,
    Sequence,
    concatenate_datasets,
    get_dataset_config_names,
    interleave_datasets,
    load_dataset,
    load_from_disk,
)
from datasets.distributed import split_dataset_by_node
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

import wandb
from tqdm import tqdm

torch.manual_seed(0)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(0)
    if torch.cuda.get_device_capability()[0] >= 8:
        torch.set_float32_matmul_precision("high")

PG_CPU = None

from data.advanced_datasets import ConstantLengthDataset
from data.collators import VQACollator
from data.data_utils import synchronized_dataloader_step
from data.datasets import VQADataset
from data.processors import get_image_processor, get_tokenizer
from models.config import PRESET_NAMES, TrainConfig, VLMConfig, get_preset_configs
from models.vision_language_model import VisionLanguageModel

# Otherwise, the tokenizer will throw a warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import warnings

warnings.filterwarnings("ignore", message=".*Length of IterableDataset.*")

# Fix for "Decompressed data too large" error with certain PNGs
import PIL.PngImagePlugin

PIL.PngImagePlugin.MAX_TEXT_CHUNK = 100 * 1024 * 1024


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    numpy.random.seed(worker_seed)
    random.seed(worker_seed)


def init_dist():
    dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    # torch.cuda.manual_seed(0)           # seed *this* GPU only


def destroy_dist():
    dist.destroy_process_group()


def is_dist():
    return dist.is_available() and dist.is_initialized()


def is_master():
    return dist.get_rank() == 0 if is_dist() else True


def get_world_size():
    return dist.get_world_size() if is_dist() else 1


def get_rank():
    return dist.get_rank() if is_dist() else 0


def dist_gather(obj):
    """
    Gather *any* picklable object from every rank without allocating
    temporary CUDA buffers.  Returns a list [rank0_obj, rank1_obj, …].

    Falls back to a single-rank list when torch.distributed is not initialised.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return [obj]

    result = [None] * dist.get_world_size()
    dist.all_gather_object(result, obj, group=PG_CPU)  # CPU path
    return result


def dist_mean_scalar(x: float | int) -> float:
    if not (dist.is_available() and dist.is_initialized()):
        return float(x)

    t = torch.tensor(x, device=torch.cuda.current_device(), dtype=torch.float32)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)  # in‑place, returns None
    t /= dist.get_world_size()
    return t.item()


def wrap_model(model):
    local_rank = int(os.environ["LOCAL_RANK"])
    return DistributedDataParallel(
        model, device_ids=[local_rank], output_device=local_rank
    )


def get_run_name(train_cfg: TrainConfig, vlm_cfg: VLMConfig):
    batch_size = f"bs{int(train_cfg.batch_size * get_world_size() * train_cfg.gradient_accumulation_steps)}"
    max_training_steps = f"{train_cfg.max_training_steps}"
    learning_rate = f"lr_vision_{train_cfg.lr_vision_backbone}-language_{train_cfg.lr_language_backbone}-{train_cfg.lr_mp}"
    num_gpus = f"{get_world_size()}xGPU"
    date = time.strftime("%m%d-%H%M%S")
    vit = f"{vlm_cfg.vit_model_type.split('/')[-1]}" + f"_{vlm_cfg.max_img_size}"
    mp = f"mp{vlm_cfg.mp_pixel_shuffle_factor}"
    llm = f"{vlm_cfg.lm_model_type.split('/')[-1]}"

    return f"nanoVLM_{vit}_{mp}_{llm}_{num_gpus}_{batch_size}_{max_training_steps}_{learning_rate}_{date}"


def _harmonize_streaming_columns(datasets_list):
    """Keep only common columns across streaming datasets so interleaving doesn't hit schema mismatches."""
    if len(datasets_list) <= 1:
        return datasets_list
    column_sets = [
        set(ds.column_names) for ds in datasets_list if getattr(ds, "column_names", None)
    ]
    if len(column_sets) != len(datasets_list):
        return datasets_list
    common_cols = set.intersection(*column_sets)
    if not common_cols:
        return datasets_list
    harmonized = []
    for ds in datasets_list:
        extra_cols = [c for c in ds.column_names if c not in common_cols]
        if extra_cols:
            ds = ds.remove_columns(extra_cols)
        harmonized.append(ds)
    return harmonized


def _disable_image_decoding(ds):
    """Defer PIL decoding to VQADataset so missing/corrupt images are skipped cleanly and val RAM stays low."""
    features = getattr(ds, "features", None)
    if not features or "images" not in features:
        return ds
    img_feat = features["images"]
    try:
        if isinstance(img_feat, HFImage):
            return ds.cast_column("images", HFImage(decode=False))
        if hasattr(img_feat, "feature") and isinstance(img_feat.feature, HFImage):
            return ds.cast_column("images", Sequence(HFImage(decode=False)))
    except Exception:
        pass
    return ds


def get_dataloaders(train_cfg: TrainConfig, vlm_cfg: VLMConfig):
    print(f"Getting dataloaders from {train_cfg.train_dataset_path} (streaming={train_cfg.stream_dataset})")
    # Create datasets
    image_processor = get_image_processor(
        vlm_cfg.max_img_size, vlm_cfg.vit_img_size, vlm_cfg.resize_to_max_side_len
    )
    tokenizer = get_tokenizer(
        vlm_cfg.lm_tokenizer, vlm_cfg.vlm_extra_tokens, vlm_cfg.lm_chat_template
    )

    dataset_names_to_load = train_cfg.train_dataset_name
    if "shards" in train_cfg.train_dataset_name:
        print("Loading shards")
        total_shards = 56
        dataset_names_to_load = [
            train_cfg.train_dataset_path + f"/shard_{i}" for i in range(total_shards)
        ]

    if "all" in dataset_names_to_load:
        dataset_names_to_load = get_dataset_config_names(train_cfg.train_dataset_path)

    if train_cfg.exclude_dataset_names:
        excluded = set(train_cfg.exclude_dataset_names)
        dataset_names_to_load = [
            name for name in dataset_names_to_load if name not in excluded
        ]

    # Load and combine all training datasets
    combined_train_data = []

    for dataset_name in dataset_names_to_load:
        if is_master():
            print(f"Loading dataset: {dataset_name}")
        if "shard_" in dataset_name:
            try:
                train_ds = load_from_disk(dataset_name)
                combined_train_data.append(train_ds)
                continue
            except Exception as e:
                print(
                    f"Warning: Failed to load dataset shard '{dataset_name}' from '{train_cfg.train_dataset_path}'. Error: {e}"
                )
                continue
        try:
            train_ds = load_dataset(
                train_cfg.train_dataset_path,
                dataset_name,
                split="train",
                streaming=train_cfg.stream_dataset,
            )
            train_ds = _disable_image_decoding(train_ds)
            if not train_cfg.stream_dataset:
                train_ds[0]
            combined_train_data.append(train_ds)
        except Exception as e:
            if is_master():
                print(
                    f"Warning: Failed to load dataset config '{dataset_name}' from '{train_cfg.train_dataset_path}'. Error: {e}"
                )
            continue

    if not combined_train_data:
        raise ValueError(
            "No valid datasets were loaded. Please check your dataset path and configurations."
        )

    if len(combined_train_data) == 1:
        train_ds = combined_train_data[0]
    elif train_cfg.stream_dataset:
        # Interleave streaming subsets so validation and training see a balanced mixture
        # instead of exhausting subset 0 before ever seeing subset 1.
        combined_train_data = _harmonize_streaming_columns(combined_train_data)
        train_ds = interleave_datasets(
            combined_train_data,
            seed=0,
            stopping_strategy="all_exhausted",
        )
    else:
        train_ds = concatenate_datasets(combined_train_data)

    if not train_cfg.stream_dataset:
        train_ds = train_ds.shuffle(
            seed=0
        )  # Shuffle the training dataset, so train and val get equal contributions from all concatenated datasets

    if is_dist():  # Shard across DDP ranks
        if train_cfg.stream_dataset:
            train_ds = split_dataset_by_node(
                train_ds, rank=get_rank(), world_size=get_world_size()
            )
        else:
            train_ds = train_ds.shard(num_shards=get_world_size(), index=get_rank())

    if train_cfg.stream_dataset and train_cfg.shuffle_buffer_size > 0:
        train_ds = train_ds.shuffle(
            seed=0, buffer_size=train_cfg.shuffle_buffer_size
        )

    val_size = int(train_cfg.val_size / get_world_size())
    if is_master():
        print(f"Val size per GPU: {val_size}")

    if train_cfg.stream_dataset:
        # Materialize the small validation split once in RAM so we use zero disk space
        # and don't re-stream val examples from HF Hub on every evaluation step.
        val_ds = list(train_ds.take(val_size)) if val_size > 0 else []
        if val_size > 0:
            train_ds = train_ds.skip(val_size)
    else:
        val_ds = train_ds.select(range(val_size))
        train_ds = train_ds.select(range(val_size, len(train_ds)))

    train_dataset = VQADataset(
        train_ds,
        tokenizer,
        image_processor,
        vlm_cfg.mp_image_token_length,
        train_cfg.relevance_min_rating,
        train_cfg.image_correspondence_min_rating,
        train_cfg.visual_dependency_min_rating,
        train_cfg.formatting_min_rating,
    )
    val_dataset = VQADataset(
        val_ds,
        tokenizer,
        image_processor,
        vlm_cfg.mp_image_token_length,
        train_cfg.relevance_min_rating,
        train_cfg.image_correspondence_min_rating,
        train_cfg.visual_dependency_min_rating,
        train_cfg.formatting_min_rating,
    )

    train_dataset = ConstantLengthDataset(
        train_dataset,
        infinite=False,
        max_sample_length=train_cfg.max_sample_length,
        seq_length=vlm_cfg.lm_max_length,
        num_of_sequences=train_cfg.batch_size * 4,
        queue_size=8,
        max_images_per_example=train_cfg.max_images_per_example,
        max_images_per_knapsack=train_cfg.max_images_per_knapsack,
    )

    val_dataset = ConstantLengthDataset(
        val_dataset,
        infinite=False,
        max_sample_length=train_cfg.max_sample_length,
        seq_length=vlm_cfg.lm_max_length,
        num_of_sequences=train_cfg.batch_size * 4,
        queue_size=4,
        max_images_per_example=train_cfg.max_images_per_example,
        max_images_per_knapsack=train_cfg.max_images_per_knapsack,
    )

    # Create collators
    vqa_collator = VQACollator(tokenizer, vlm_cfg.lm_max_length)

    g = torch.Generator()
    g.manual_seed(0)

    # For streaming IterableDatasets, PyTorch DataLoader workers split by num_shards.
    # Capping num_workers to num_shards avoids idle/broken workers on small-shard streams,
    # while allowing full parallelism on sharded datasets like FineVisionMax (10,000 shards).
    if train_cfg.stream_dataset:
        num_shards = getattr(train_ds, "num_shards", 1) or 1
        train_num_workers = min(train_cfg.num_workers, num_shards)
        val_num_workers = 0  # val_ds is already materialized in RAM
    else:
        train_num_workers = train_cfg.num_workers
        val_num_workers = 1 if train_cfg.num_workers > 0 else 0

    if is_master():
        print(
            f"DataLoader workers: train={train_num_workers}, val={val_num_workers}"
            + (
                f" (stream num_shards={getattr(train_ds, 'num_shards', 'N/A')})"
                if train_cfg.stream_dataset
                else ""
            )
        )

    use_pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg.batch_size,  # =per device BS in DDP
        collate_fn=vqa_collator,
        num_workers=train_num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=False,
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=g,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg.batch_size,
        collate_fn=vqa_collator,
        num_workers=val_num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=False,
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=g,
    )

    iter_train_loader = iter(train_loader)
    iter_val_loader = iter(val_loader)

    return train_loader, val_loader, iter_train_loader, iter_val_loader


# Cosine learning rate schedule with warmup (from Karpathy)
# https://github.com/karpathy/build-nanogpt/blob/master/train_gpt2.py#L353
def get_lr(it, max_lr, max_steps):
    min_lr = max_lr * 0.1
    warmup_steps = max_steps * 0.03
    # 1) linear warmup for warmup_iters steps
    if it < warmup_steps:
        return max_lr * (it + 1) / warmup_steps
    # 2) if it > lr_decay_iters, return min learning rate
    if it > max_steps:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (
        1.0 + math.cos(math.pi * decay_ratio)
    )  # coeff starts at 1 and goes to 0
    return min_lr + coeff * (max_lr - min_lr)


def train(train_cfg: TrainConfig, vlm_cfg: VLMConfig):
    train_loader, val_loader, iter_train_loader, iter_val_loader = get_dataloaders(
        train_cfg, vlm_cfg
    )

    if is_dist():
        print("Rank", get_rank(), "Waiting for all workers to get dataloaders...")
        if is_master():
            print("Waiting for all workers to get dataloaders...")
        dist.barrier(device_ids=int(os.environ["LOCAL_RANK"]))
        if is_master():
            print("All workers have gotten dataloaders.")

    run_name = get_run_name(train_cfg, vlm_cfg)
    if train_cfg.log_wandb and is_master():
        run = wandb.init(
            entity=train_cfg.wandb_entity,
            project="nanoVLM",
            config={"VLMConfig": asdict(vlm_cfg), "TrainConfig": asdict(train_cfg)},
            name=run_name,
        )
        # Define a custom x-axis for lmms-eval metrics
        lmms_eval_step = "<lmms-eval-step>"
        run.define_metric(name="lmms_eval/*", step_metric=lmms_eval_step)

    # Initialize model
    if train_cfg.resume_from_vlm_checkpoint:
        print(f"Resuming from VLM checkpoint: {vlm_cfg.vlm_checkpoint_path}")
        model = VisionLanguageModel.from_pretrained(vlm_cfg.vlm_checkpoint_path)
    else:
        model = VisionLanguageModel(
            vlm_cfg, load_backbone=vlm_cfg.vlm_load_backbone_weights
        )

    if is_master():
        print(
            f"nanoVLM initialized with {sum(p.numel() for p in model.parameters()):,} parameters"
        )
        print(
            f"Training summary{' (global)' if is_dist() else ''}: {-1 * get_world_size()} samples, batch size {int(train_cfg.batch_size * get_world_size() * train_cfg.gradient_accumulation_steps)}{', training on ' + str(get_world_size()) + ' GPUs' if is_dist() else ''}"
        )
        if is_dist():
            print(f"Training summary per GPU: batch size {train_loader.batch_size}")
        print(
            f"Validation summary{' (global)' if is_dist() else ''}: {-1 * get_world_size()} samples, batch size {int(train_cfg.batch_size * get_world_size() * train_cfg.gradient_accumulation_steps)}{', training on ' + str(get_world_size()) + ' GPUs' if is_dist() else ''}"
        )
        if is_dist():
            print(f"Validation summary per GPU: batch size {val_loader.batch_size}")

    # Define optimizer groups
    # Since we have pretrained vision and language backbones, but a newly initialized modality projection layer, it doesn't make sense to train them with the same learning rate
    # You could opt to fully freeze the backbones and only train the MP layer, but finetuning them with a lower learning rate makes the training as a whole easier
    param_groups = []
    if train_cfg.lr_mp > 0:
        param_groups.append(
            {"params": list(model.MP.parameters()), "lr": train_cfg.lr_mp}
        )
    else:
        for p in list(model.MP.parameters()):
            p.requires_grad = False
    if train_cfg.lr_vision_backbone > 0:
        param_groups.append(
            {
                "params": list(model.vision_encoder.parameters()),
                "lr": train_cfg.lr_vision_backbone,
            }
        )
    else:
        for p in list(model.vision_encoder.parameters()):
            p.requires_grad = False
    if train_cfg.lr_language_backbone > 0:
        param_groups.append(
            {
                "params": list(model.decoder.parameters()),
                "lr": train_cfg.lr_language_backbone,
            }
        )
    else:
        for p in list(model.decoder.parameters()):
            p.requires_grad = False

    optimizer = optim.AdamW(param_groups)
    all_params = [p for group in optimizer.param_groups for p in group["params"]]

    device = (
        torch.device("cuda")
        if torch.cuda.is_available()
        else torch.device("mps")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else torch.device("cpu")
    )
    if device.type == "mps":
        torch.backends.mps.enable_fallback_to_cpu = True
        torch.mps.empty_cache()

    print(f"Using device: {device}")
    model.to(device)

    if train_cfg.compile:
        model = torch.compile(model)
    if is_dist():
        print("Wrapping model for DDP")
        model = wrap_model(model)
        print("Model wrapped for DDP")

    epoch_times = []
    best_val_loss = float("inf")
    best_model_path = None
    saved_checkpoints = []
    logged_eval_steps = set()
    global_step = 0
    epoch = 0

    # Training stats accumulators
    accumulated_stats = {
        "tokens_per_second": [],
        "data_load_time": [],
        "fw_bw_time": [],
        "post_process_time": [],
        "images_per_sample": [],
    }

    print("Starting training loop")
    pbar = tqdm(
        total=train_cfg.max_training_steps,
        desc="Training",
        disable=not is_master(),
        dynamic_ncols=True,
    )

    while global_step < train_cfg.max_training_steps:
        epoch += 1
        epoch_start_time = time.time()
        model.train()
        total_train_loss = 0
        total_tokens_processed = 0
        num_batches = 0
        optimizer.zero_grad()
        data_load_start = time.time()

        for i, batch in enumerate(
            synchronized_dataloader_step(iter_train_loader, is_dist())
        ):
            is_update_step = (i + 1) % train_cfg.gradient_accumulation_steps == 0
            batch_start_time = time.time()
            images = batch["images"]
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            data_load_time = time.time() - data_load_start

            # When using DDP with gradient accumulation,
            # skip gradient synchronization on intermediate steps to save time.
            # Gradients only need to be synced at the end of each accumulation cycle.
            if (
                is_dist()
                and train_cfg.gradient_accumulation_steps > 1
                and not is_update_step
            ):
                context = model.no_sync()
            else:
                context = contextlib.nullcontext()

            fw_bw_start = time.time()
            autocast_context = torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16
                if device.type in ["cuda", "cpu"]
                else torch.float16,
            )
            with autocast_context:
                with context:
                    _, loss = model(
                        input_ids, images, attention_mask=attention_mask, targets=labels
                    )

            if train_cfg.gradient_accumulation_steps > 1:
                loss = loss / train_cfg.gradient_accumulation_steps

            loss.backward()

            fw_bw_time = time.time() - fw_bw_start
            post_process_start = time.time()
            if is_update_step:
                if train_cfg.max_grad_norm is not None:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        all_params, max_norm=train_cfg.max_grad_norm
                    )

                param_group_idx = 0
                if train_cfg.lr_mp > 0:
                    adj_lr_mp = get_lr(
                        global_step, train_cfg.lr_mp, train_cfg.max_training_steps
                    )
                    optimizer.param_groups[param_group_idx]["lr"] = adj_lr_mp
                    param_group_idx += 1

                if train_cfg.lr_vision_backbone > 0:
                    adj_lr_vision_backbone = get_lr(
                        global_step,
                        train_cfg.lr_vision_backbone,
                        train_cfg.max_training_steps,
                    )
                    optimizer.param_groups[param_group_idx]["lr"] = (
                        adj_lr_vision_backbone
                    )
                    param_group_idx += 1

                if train_cfg.lr_language_backbone > 0:
                    adj_lr_language_backbone = get_lr(
                        global_step,
                        train_cfg.lr_language_backbone,
                        train_cfg.max_training_steps,
                    )
                    optimizer.param_groups[param_group_idx]["lr"] = (
                        adj_lr_language_backbone
                    )

                optimizer.step()
                optimizer.zero_grad()

            batch_loss = loss.item()
            if train_cfg.gradient_accumulation_steps > 1:
                batch_loss = batch_loss * train_cfg.gradient_accumulation_steps
            total_train_loss += batch_loss
            num_batches += 1

            num_tokens = torch.sum(
                attention_mask
            ).item()  # Sum of attention mask gives number of tokens
            total_tokens_processed += num_tokens
            post_process_time = time.time() - post_process_start

            images_per_sample = [len(image_pack) for image_pack in images]

            batch_end_time = time.time()
            batch_duration = batch_end_time - batch_start_time
            tokens_per_second = (
                get_world_size() * num_tokens / batch_duration
            )  # Multiply by world size to get global tokens/s

            # Accumulate training stats
            accumulated_stats["tokens_per_second"].append(tokens_per_second)
            accumulated_stats["data_load_time"].append(data_load_time)
            accumulated_stats["fw_bw_time"].append(fw_bw_time)
            accumulated_stats["post_process_time"].append(post_process_time)
            accumulated_stats["images_per_sample"].extend(images_per_sample)

            is_last_step = is_update_step and (
                global_step + 1 >= train_cfg.max_training_steps
            )
            if (
                train_cfg.eval_in_epochs
                and is_update_step
                and (global_step % train_cfg.eval_interval == 0 or is_last_step)
            ):
                if is_master():
                    tqdm.write("Starting evaluation")
                model.eval()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                with torch.no_grad():
                    total_val_loss = 0
                    val_batches = 0
                    for batch in synchronized_dataloader_step(
                        iter_val_loader, is_dist()
                    ):
                        if val_batches > 64:
                            if is_master():
                                tqdm.write(f"Evaluated {val_batches} batches")
                            break
                        images = batch["images"]
                        input_ids = batch["input_ids"].to(device)
                        labels = batch["labels"].to(device)
                        attention_mask = batch["attention_mask"].to(device)

                        with autocast_context:
                            _, loss = model(
                                input_ids,
                                images,
                                attention_mask=attention_mask,
                                targets=labels,
                            )

                        total_val_loss += loss.item()
                        val_batches += 1

                    iter_val_loader = iter(val_loader)
                    avg_val_loss = (
                        total_val_loss / val_batches if val_batches > 0 else 0
                    )
                    avg_val_loss = (
                        mean(dist_gather(avg_val_loss)) if is_dist() else avg_val_loss
                    )

                    checkpoint_path_step = ""
                    if is_master():
                        # Save a checkpoint for this evaluation step
                        checkpoint_path_step = os.path.join(
                            vlm_cfg.vlm_checkpoint_path, run_name, f"step_{global_step}"
                        )
                        save_model = (
                            model.module if is_dist() else model
                        )  # unwrap the model for saving if DDP
                        if hasattr(save_model, "_orig_mod"):
                            save_model = save_model._orig_mod
                        save_model.save_pretrained(save_directory=checkpoint_path_step)
                        saved_checkpoints.append(checkpoint_path_step)

                        if (
                            train_cfg.use_lmms_eval
                            and (
                                global_step % (train_cfg.eval_interval * 2) == 0
                                or is_last_step
                            )
                        ):
                            from evaluation import cli_evaluate

                            # During your validation loop
                            eval_args = argparse.Namespace(
                                model=checkpoint_path_step,
                                tasks=train_cfg.lmms_eval_tasks,
                                batch_size=train_cfg.lmms_eval_batch_size,
                                limit=train_cfg.lmms_eval_limit,
                            )
                            cmd = f"sbatch eval.slurm {checkpoint_path_step} {global_step} {run_name} {train_cfg.lmms_eval_limit} {train_cfg.lmms_eval_tasks} {train_cfg.lmms_eval_batch_size}"
                            if train_cfg.use_slurm:
                                tqdm.write(f"Submitting evaluation job: {cmd}")
                                subprocess.run(cmd, shell=True)
                            else:
                                results = cli_evaluate(args=eval_args)
                                tqdm.write(f"Evaluation results: {results}")
                                if train_cfg.log_wandb and results:
                                    eval_tasks = [t.strip() for t in train_cfg.lmms_eval_tasks.split(",")]
                                    for result in results:
                                        if result is not None:
                                            lmms_results = result.get("results", {})
                                            metrics = {
                                                f"lmms_eval/{task}/{metric}": value
                                                for task, task_results in lmms_results.items()
                                                if task in eval_tasks
                                                for metric, value in task_results.items()
                                            }
                                            if metrics:
                                                metrics[lmms_eval_step] = global_step
                                                run.log(metrics, step=global_step)

                    if avg_val_loss < best_val_loss:
                        best_val_loss = avg_val_loss
                        if is_master():
                            best_model_path = checkpoint_path_step

                    if (
                        is_master()
                        and train_cfg.save_total_limit is not None
                        and train_cfg.save_total_limit > 0
                    ):
                        while len(saved_checkpoints) > train_cfg.save_total_limit:
                            oldest = saved_checkpoints[0]
                            if oldest == best_model_path:
                                # Keep best checkpoint; try deleting the next oldest instead
                                if len(saved_checkpoints) > train_cfg.save_total_limit + 1:
                                    to_remove = saved_checkpoints.pop(1)
                                    shutil.rmtree(to_remove, ignore_errors=True)
                                else:
                                    break
                            else:
                                saved_checkpoints.pop(0)
                                shutil.rmtree(oldest, ignore_errors=True)

                    if is_master():
                        tqdm.write(
                            f"Step: {global_step}, Val Loss: {avg_val_loss:.4f}, Tokens/s: {tokens_per_second:.2f}"
                        )
                        if train_cfg.log_wandb:
                            run.log({"val/loss": avg_val_loss}, step=global_step)

                model.train()

            # Log training stats every N steps (ALL RANKS must participate in collective ops)
            if (
                global_step % train_cfg.stats_log_interval == 0
                and len(accumulated_stats["tokens_per_second"]) > 0
                and is_update_step
            ):
                # ALL RANKS: Perform collective operations for training stats
                stats = {}
                for key in [
                    "tokens_per_second",
                    "data_load_time",
                    "fw_bw_time",
                    "post_process_time",
                    "images_per_sample",
                ]:
                    if is_dist():
                        all_values = dist_gather(accumulated_stats[key])
                        all_values_flat = [
                            item for sublist in all_values for item in sublist
                        ]  # Flatten list of lists
                        stats[f"avg_{key}"] = mean(all_values_flat)
                    else:
                        stats[f"avg_{key}"] = mean(accumulated_stats[key])

                for key in [
                    "data_load_time",
                    "fw_bw_time",
                    "post_process_time",
                    "images_per_sample",
                ]:
                    if is_dist():
                        all_values = dist_gather(accumulated_stats[key])
                        all_values_flat = [
                            item for sublist in all_values for item in sublist
                        ]
                        stats[f"max_{key}"] = max(all_values_flat)
                    else:
                        stats[f"max_{key}"] = max(accumulated_stats[key])

                if is_dist():
                    all_images_values = dist_gather(
                        accumulated_stats["images_per_sample"]
                    )
                    all_images_flat = [
                        item for sublist in all_images_values for item in sublist
                    ]
                    stats["min_images_per_sample"] = min(all_images_flat)
                else:
                    stats["min_images_per_sample"] = min(
                        accumulated_stats["images_per_sample"]
                    )

                # MASTER ONLY: Log to wandb
                if train_cfg.log_wandb and is_master():
                    run.log(
                        {f"train/{key}": value for key, value in stats.items()},
                        step=global_step,
                    )

                    # Check for and log new lmms-eval results
                    eval_results_dir = os.path.join("eval_results", run_name)
                    if os.path.exists(eval_results_dir):
                        logged_results_count = 0
                        for result_file in os.listdir(eval_results_dir):
                            # Match only files like "step_1234.json" (no extra text)
                            match = re.fullmatch(r"step_(\d+)\.json", result_file)
                            if not match:
                                continue  # skip if the filename has extra text like taskname

                            try:
                                step = int(match.group(1))
                                if step not in logged_eval_steps:
                                    with open(
                                        os.path.join(eval_results_dir, result_file), "r"
                                    ) as f:
                                        eval_data = json.load(f)

                                    lmms_results = eval_data.get("results", {})
                                    eval_tasks = [t.strip() for t in train_cfg.lmms_eval_tasks.split(",")]
                                    metrics = {
                                        f"lmms_eval/{task}/{metric}": value
                                        for task, task_results in lmms_results.items()
                                        if task in eval_tasks
                                        for metric, value in task_results.items()
                                    }
                                    if metrics:
                                        metrics[lmms_eval_step] = eval_data[
                                            "global_step"
                                        ]
                                        if logged_results_count > 0:
                                            tqdm.write(
                                                f"Logging more than one lmms-eval result for step {global_step}, try to avoid this."
                                            )
                                        run.log(
                                            metrics,
                                            step=global_step + logged_results_count,
                                        )
                                        logged_results_count += 1
                                        tqdm.write(
                                            f"Logged lmms-eval results from step {eval_data['global_step']}"
                                        )

                                    logged_eval_steps.add(step)
                            except (ValueError, KeyError, json.JSONDecodeError) as e:
                                tqdm.write(
                                    f"Warning: Could not process eval result file {result_file}. Error: {e}"
                                )
                                continue

                # ALL RANKS: Reset accumulators
                for key in accumulated_stats:
                    accumulated_stats[key] = []

            # Log batch loss
            if is_update_step:
                # ALL RANKS: gather loss from all ranks if DDP
                if is_dist():
                    batch_loss_gathered = dist_mean_scalar(batch_loss)
                else:
                    batch_loss_gathered = batch_loss

                # MASTER ONLY: Log to wandb
                if train_cfg.log_wandb and is_master():
                    run.log(
                        {
                            "train/batch_loss": batch_loss_gathered,
                            **(
                                {"train/grad_norm": grad_norm}
                                if train_cfg.max_grad_norm is not None
                                else {}
                            ),
                        },
                        step=global_step,
                    )

            if is_update_step:
                pbar.set_postfix(
                    epoch=epoch,
                    loss=f"{batch_loss_gathered:.4f}",
                    lr=(
                        f"{optimizer.param_groups[0]['lr']:.2e}"
                        if optimizer.param_groups
                        else "0"
                    ),
                    tok_s=f"{tokens_per_second:.0f}",
                    refresh=False,
                )
                pbar.update(1)
                global_step += 1
                if global_step >= train_cfg.max_training_steps:
                    break
            data_load_start = time.time()

        if hasattr(train_loader.dataset, "set_epoch"):
            train_loader.dataset.set_epoch(epoch)
        iter_train_loader = iter(train_loader)
        avg_train_loss = total_train_loss / num_batches if num_batches > 0 else 0.0
        # gather average batch loss from all ranks if DDP
        avg_train_loss = (
            mean(dist_gather(avg_train_loss)) if is_dist() else avg_train_loss
        )

        epoch_end_time = time.time()
        epoch_duration = epoch_end_time - epoch_start_time
        epoch_times.append(epoch_duration)

        # gather and sum total_tokens_processed across all ranks if DDP
        total_tokens_processed = (
            sum(dist_gather(total_tokens_processed))
            if is_dist()
            else total_tokens_processed
        )
        epoch_tokens_per_second = (
            total_tokens_processed / epoch_duration if epoch_duration > 0 else 0.0
        )

        if is_master():
            if train_cfg.log_wandb:
                run.log(
                    {
                        "train/epoch_loss": avg_train_loss,
                        "train/epoch_duration": epoch_duration,
                        "train/epoch_tokens_per_second": epoch_tokens_per_second,
                    }
                )

            tqdm.write(
                f"Epoch: {epoch}, Step: {global_step}/{train_cfg.max_training_steps}, Train Loss: {avg_train_loss:.4f} | Time: {epoch_duration:.2f}s | T/s: {epoch_tokens_per_second:.2f}"
            )

    pbar.close()

    # Summary Statistics
    if is_master():
        avg_epoch_time = sum(epoch_times) / len(epoch_times) if epoch_times else 0.0
        total_training_time = sum(epoch_times)
        batch_size = int(
            train_cfg.batch_size
            * get_world_size()
            * train_cfg.gradient_accumulation_steps
        )
        total_samples_processed = batch_size * global_step
        avg_time_per_sample = (
            total_training_time / total_samples_processed
            if total_samples_processed > 0
            else 0.0
        )
        print(f"Average time per epoch: {avg_epoch_time:.2f}s")
        print(f"Average time per sample: {avg_time_per_sample:.4f}s")

        # Push the best model to the hub when explicitly enabled
        if train_cfg.push_to_hub and vlm_cfg.hf_repo_name is not None and best_model_path:
            print(
                f"Training complete. Pushing best model from {best_model_path} to Hugging Face Hub..."
            )
            hf_model = VisionLanguageModel.from_pretrained(best_model_path)
            hf_model.push_to_hub(vlm_cfg.hf_repo_name)

        if train_cfg.log_wandb:
            run.summary["avg_epoch_time"] = avg_epoch_time
            run.summary["avg_time_per_sample"] = avg_time_per_sample
            run.finish()


def main():
    global PG_CPU
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--preset",
        type=str,
        choices=PRESET_NAMES,
        default=None,
        help=f"Named training preset ({', '.join(PRESET_NAMES)})",
    )
    parser.add_argument(
        "--lr_mp", type=float, help="Learning rate for the mapping network"
    )
    parser.add_argument(
        "--lr_vision_backbone", type=float, help="Learning rate for the vision backbone"
    )
    parser.add_argument(
        "--lr_language_backbone",
        type=float,
        help="Learning rate for the language backbone",
    )
    parser.add_argument(
        "--batch_size", type=int, help="Per-device batch size"
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        help="Gradient accumulation steps",
    )
    parser.add_argument(
        "--max_training_steps", type=int, help="Maximum optimizer update steps"
    )
    parser.add_argument(
        "--val_size", type=int, help="Total validation samples across all GPUs"
    )
    parser.add_argument(
        "--eval_interval", type=int, help="Steps between validation & checkpointing"
    )
    parser.add_argument(
        "--num_workers", type=int, help="Number of DataLoader workers"
    )
    parser.add_argument(
        "--shuffle_buffer_size",
        type=int,
        help="Shuffle buffer size for streaming datasets (0 disables)",
    )
    parser.add_argument(
        "--save_total_limit",
        type=int,
        help="Max checkpoints to keep on disk (best + latest)",
    )
    parser.add_argument(
        "--vlm_checkpoint_path",
        type=str,
        help="Path to the VLM checkpoint for loading or saving",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use torch.compile to optimize the model",
    )
    parser.add_argument(
        "--stream_dataset",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Stream dataset directly from Hugging Face Hub without local disk storage",
    )
    parser.add_argument(
        "--log_wandb",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Log metrics to Weights & Biases",
    )
    parser.add_argument(
        "--no_log_wandb", action="store_true", help="Do not log to wandb"
    )
    parser.add_argument(
        "--use_lmms_eval",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run lmms-eval during training checkpoints",
    )
    parser.add_argument(
        "--lmms_eval_tasks",
        type=str,
        help="Comma-separated lmms-eval task names (e.g. 'mmstar,mmmu,ocrbench')",
    )
    parser.add_argument(
        "--lmms_eval_limit",
        type=float,
        help="Limit number (or fraction < 1) of examples per lmms-eval task",
    )
    parser.add_argument(
        "--lmms_eval_batch_size",
        type=int,
        help="Batch size for lmms-eval",
    )
    parser.add_argument(
        "--push_to_hub",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Push the best model checkpoint to Hugging Face Hub after training",
    )
    parser.add_argument(
        "--resume_from_vlm_checkpoint",
        action="store_true",
        default=False,
        help="Resume training from VLM checkpoint specified by vlm_checkpoint_path",
    )
    parser.add_argument("--train_dataset_path", type=str, help="Train dataset path")
    parser.add_argument(
        "--train_dataset_name",
        type=str,
        help="Comma-separated dataset config names (e.g. 'default', 'all', or 'aokvqa,chartqa')",
    )
    parser.add_argument(
        "--exclude_dataset_names",
        type=str,
        help="Comma-separated dataset config names to exclude (e.g. 'clevr_math,okvqa')",
    )
    parser.add_argument(
        "--relevance_min_rating",
        type=int,
        help="Minimum relevance rating of images per sample",
    )
    parser.add_argument(
        "--image_correspondence_min_rating",
        type=int,
        help="Minimum image correspondence rating of images per sample",
    )
    parser.add_argument(
        "--visual_dependency_min_rating",
        type=int,
        help="Minimum visual dependency rating of images per sample",
    )
    parser.add_argument(
        "--formatting_min_rating",
        type=int,
        help="Minimum formatting rating of images per sample",
    )

    args = parser.parse_args()

    if args.preset is not None:
        vlm_cfg, train_cfg = get_preset_configs(args.preset)
    else:
        vlm_cfg = VLMConfig()
        train_cfg = TrainConfig()

    if args.lr_mp is not None:
        train_cfg.lr_mp = args.lr_mp
    if args.lr_vision_backbone is not None:
        train_cfg.lr_vision_backbone = args.lr_vision_backbone
    if args.lr_language_backbone is not None:
        train_cfg.lr_language_backbone = args.lr_language_backbone
    if args.batch_size is not None:
        train_cfg.batch_size = args.batch_size
    if args.gradient_accumulation_steps is not None:
        train_cfg.gradient_accumulation_steps = args.gradient_accumulation_steps
    if args.max_training_steps is not None:
        train_cfg.max_training_steps = args.max_training_steps
    if args.val_size is not None:
        train_cfg.val_size = args.val_size
    if args.eval_interval is not None:
        train_cfg.eval_interval = args.eval_interval
    if args.num_workers is not None:
        train_cfg.num_workers = args.num_workers
    if args.shuffle_buffer_size is not None:
        train_cfg.shuffle_buffer_size = args.shuffle_buffer_size
    if args.save_total_limit is not None:
        train_cfg.save_total_limit = args.save_total_limit
    if args.vlm_checkpoint_path is not None:
        vlm_cfg.vlm_checkpoint_path = args.vlm_checkpoint_path
    if args.compile is not None:
        train_cfg.compile = args.compile
    if args.stream_dataset is not None:
        train_cfg.stream_dataset = args.stream_dataset
    if args.log_wandb is not None:
        train_cfg.log_wandb = args.log_wandb
    if args.no_log_wandb is True:
        train_cfg.log_wandb = False
    if args.use_lmms_eval is not None:
        train_cfg.use_lmms_eval = args.use_lmms_eval
    if args.lmms_eval_tasks is not None:
        train_cfg.lmms_eval_tasks = args.lmms_eval_tasks
    if args.lmms_eval_limit is not None:
        train_cfg.lmms_eval_limit = args.lmms_eval_limit
    if args.lmms_eval_batch_size is not None:
        train_cfg.lmms_eval_batch_size = args.lmms_eval_batch_size
    if args.push_to_hub is not None:
        train_cfg.push_to_hub = args.push_to_hub
    if args.train_dataset_path is not None:
        train_cfg.train_dataset_path = args.train_dataset_path
    if args.train_dataset_name is not None:
        train_cfg.train_dataset_name = tuple(
            name.strip() for name in args.train_dataset_name.split(",") if name.strip()
        )
    if args.exclude_dataset_names is not None:
        train_cfg.exclude_dataset_names = tuple(
            name.strip() for name in args.exclude_dataset_names.split(",") if name.strip()
        )
    if args.relevance_min_rating is not None:
        train_cfg.relevance_min_rating = args.relevance_min_rating
    if args.image_correspondence_min_rating is not None:
        train_cfg.image_correspondence_min_rating = args.image_correspondence_min_rating
    if args.visual_dependency_min_rating is not None:
        train_cfg.visual_dependency_min_rating = args.visual_dependency_min_rating
    if args.formatting_min_rating is not None:
        train_cfg.formatting_min_rating = args.formatting_min_rating

    if args.resume_from_vlm_checkpoint and args.vlm_checkpoint_path is not None:
        train_cfg.resume_from_vlm_checkpoint = True
        # When resuming a full VLM, we don't need to load individual backbone weights from original sources
        vlm_cfg.vlm_load_backbone_weights = False

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        init_dist()
        PG_CPU = dist.new_group(backend="gloo")  # host‑RAM, zero GPU allocations

    if is_master():
        print("--- VLM Config ---")
        print(vlm_cfg)
        print("--- Train Config ---")
        print(train_cfg)

    train(train_cfg, vlm_cfg)

    if is_dist():
        destroy_dist()


if __name__ == "__main__":
    main()
