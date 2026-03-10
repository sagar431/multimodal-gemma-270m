#!/usr/bin/env python3
"""
Autoresearch experiment runner for Multimodal Gemma-270M.

Runs a time-budgeted training experiment and reports metrics.
This is the file the AI agent modifies to try different configurations.

Usage:
    python autoresearch/experiment_train.py              # Full experiment
    python autoresearch/experiment_train.py --dry-run    # Verify setup only
    python autoresearch/experiment_train.py --budget 300  # Custom time budget (seconds)
"""

import os
import sys
import time
import argparse
import logging

import torch
torch.set_float32_matmul_precision("high")

import lightning as L
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
    RichProgressBar,
    Timer,
)

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.models import MultimodalGemmaLightning
from src.data import LLaVADataModule
from src.utils.config import load_config, merge_configs

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ===========================================================================
# HYPERPARAMETERS — Edit these to experiment!
# ===========================================================================

# Model architecture
GEMMA_MODEL = "google/gemma-3-270m"
VISION_MODEL = "openai/clip-vit-large-patch14"
PROJECTOR_HIDDEN_DIM = 2048  # Hidden dim of the vision projector MLP

# LoRA configuration
LORA_R = 64                   # LoRA rank (try: 32, 64, 128, 256)
LORA_ALPHA = 128              # LoRA alpha (typically 2x rank)
LORA_DROPOUT = 0.1            # LoRA dropout
LORA_TARGET_MODULES = [       # Which modules to apply LoRA to
    "q_proj", "v_proj", "k_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# Training hyperparameters
BATCH_SIZE = 4                # Per-device batch size
ACCUMULATE_GRAD_BATCHES = 8   # Effective batch = BATCH_SIZE * ACCUMULATE_GRAD_BATCHES
LORA_LR = 2e-4               # Learning rate for LoRA adapters
PROJECTOR_LR = 1e-3           # Learning rate for vision projector
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
GRADIENT_CLIP_VAL = 1.0

# Data
USE_SUBSET = True             # Use subset for fast experiments
SUBSET_SIZE = 5000            # Number of training samples
MAX_TEXT_LENGTH = 128         # Max text token length
IMAGE_SIZE = 224              # Input image size
NUM_WORKERS = 2               # Dataloader workers

# Precision and optimization
PRECISION = "bf16-mixed"      # "bf16-mixed", "16-mixed", or "32"

# Time budget
DEFAULT_TIME_BUDGET = 600     # 10 minutes default

# ===========================================================================
# Configuration builder (constructs config dict from hyperparameters above)
# ===========================================================================

def build_config():
    """Build the full config dict from the hyperparameters above."""
    return {
        "model": {
            "gemma_model_name": GEMMA_MODEL,
            "vision_model_name": VISION_MODEL,
            "projector_hidden_dim": PROJECTOR_HIDDEN_DIM,
            "lora": {
                "r": LORA_R,
                "alpha": LORA_ALPHA,
                "dropout": LORA_DROPOUT,
                "target_modules": LORA_TARGET_MODULES,
            },
            "use_4bit": True,
            "bnb_4bit_compute_dtype": "bfloat16",
            "bnb_4bit_quant_type": "nf4",
            "use_nested_quant": False,
        },
        "training": {
            "max_epochs": 100,  # We stop by time, not epochs
            "batch_size": BATCH_SIZE,
            "accumulate_grad_batches": ACCUMULATE_GRAD_BATCHES,
            "gradient_clip_val": GRADIENT_CLIP_VAL,
            "lora_lr": LORA_LR,
            "projector_lr": PROJECTOR_LR,
            "weight_decay": WEIGHT_DECAY,
            "warmup_ratio": WARMUP_RATIO,
            "val_check_interval": 1.0,  # Validate once per epoch
            "limit_val_batches": 50,    # Limit val batches for speed
            "save_top_k": 0,            # Don't save checkpoints during experiments
            "monitor": "val/loss",
            "mode": "min",
            "precision": PRECISION,
            "strategy": "auto",
            "patience": 999,            # Disable early stopping (time-based)
            "min_delta": 0.0,
        },
        "trainer": {
            "accelerator": "gpu",
            "devices": 1,
            "num_nodes": 1,
            "log_every_n_steps": 10,
            "enable_checkpointing": False,
            "enable_progress_bar": True,
            "enable_model_summary": True,
            "fast_dev_run": False,
            "overfit_batches": 0,
            "detect_anomaly": False,
            "deterministic": False,
            "benchmark": True,
        },
        "optimization": {
            "compile_model": False,
            "use_fused_adamw": True,
        },
        "logging": {
            "use_wandb": False,
            "use_tensorboard": False,
            "use_mlflow": False,
            "wandb_project": "autoresearch-gemma",
            "wandb_name": "experiment",
            "log_model": False,
            "tb_log_dir": "logs/tensorboard",
        },
        "data": {
            "dataset_name": "liuhaotian/LLaVA-Instruct-150K",
            "cache_dir": "./data/cache",
            "num_workers": NUM_WORKERS,
            "pin_memory": True,
            "persistent_workers": True,
            "train_split": "train",
            "val_split": "train",
            "val_size": 0.05,  # 5% validation for faster experiments
            "max_length": MAX_TEXT_LENGTH,
            "truncation": True,
            "padding": True,
            "filter_long_conversations": False,
            "max_conversation_turns": 20,
            "use_subset": USE_SUBSET,
            "subset_size": SUBSET_SIZE,
            "image_size": IMAGE_SIZE,
            "image_mean": [0.48145466, 0.4578275, 0.40821073],
            "image_std": [0.26862954, 0.26130258, 0.27577711],
            "augmentation": {"enabled": False},
            "conversation": {
                "system_message": "",
                "user_prefix": "Human: ",
                "assistant_prefix": "Assistant: ",
                "turn_separator": "\n",
            },
            "filtering": {
                "min_length": 5,
                "max_length": 2000,
                "filter_empty_images": True,
                "filter_corrupt_images": True,
                "filter_long_conversations": False,
                "max_tokens_per_sample": 512,
                "min_image_questions": 0,
            },
            "preprocessing": {
                "cache_processed_data": True,
                "precompute_image_features": False,
            },
        },
        "coco": {
            "base_url": "http://images.cocodataset.org/train2017/",
            "download_timeout": 30,
            "retry_attempts": 3,
            "fallback_image_size": [224, 224],
            "fallback_image_color": "white",
        },
        "tokenizer": {
            "padding_side": "right",
            "truncation": True,
            "max_length": MAX_TEXT_LENGTH,
            "add_special_tokens": True,
        },
        "special_tokens": {
            "image_token": "<image>",
            "pad_token": "<pad>",
        },
    }


# ===========================================================================
# Time-limited training callback
# ===========================================================================

class TimeBudgetCallback(L.Callback):
    """Stop training after a fixed wall-clock time budget."""

    def __init__(self, budget_seconds: int):
        super().__init__()
        self.budget_seconds = budget_seconds
        self.start_time = None
        self.training_time = 0.0

    def on_train_start(self, trainer, pl_module):
        self.start_time = time.time()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.start_time is not None:
            self.training_time = time.time() - self.start_time
            if self.training_time >= self.budget_seconds:
                trainer.should_stop = True


# ===========================================================================
# Evaluation (DO NOT MODIFY — this is the fixed metric)
# ===========================================================================

def evaluate(trainer, model, datamodule):
    """
    Run validation and return metrics.
    This function is the ground truth — do not modify it.
    """
    results = trainer.validate(model, datamodule=datamodule, verbose=False)
    if results and len(results) > 0:
        val_loss = results[0].get("val/loss", results[0].get("val/epoch_loss", float("inf")))
    else:
        val_loss = float("inf")
    return val_loss


# ===========================================================================
# Main experiment runner
# ===========================================================================

def run_experiment(time_budget: int, dry_run: bool = False):
    """Run a single training experiment within the time budget."""
    t_start = time.time()

    # Build config from hyperparameters
    config = build_config()

    # Set seeds
    L.seed_everything(42)

    logger.info("=" * 60)
    logger.info("AUTORESEARCH EXPERIMENT")
    logger.info("=" * 60)
    logger.info(f"Time budget: {time_budget}s")
    logger.info(f"LoRA rank: {LORA_R}, alpha: {LORA_ALPHA}")
    logger.info(f"Batch size: {BATCH_SIZE} x {ACCUMULATE_GRAD_BATCHES} = {BATCH_SIZE * ACCUMULATE_GRAD_BATCHES}")
    logger.info(f"LR: LoRA={LORA_LR}, Projector={PROJECTOR_LR}")
    logger.info(f"Subset: {SUBSET_SIZE if USE_SUBSET else 'full dataset'}")
    logger.info("=" * 60)

    # Initialize model
    logger.info("Initializing model...")
    model = MultimodalGemmaLightning(config)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.1f}%)")

    # Initialize data
    logger.info("Initializing data module...")
    datamodule = LLaVADataModule(
        tokenizer=model.model.tokenizer,
        vision_processor=model.model.vision_processor,
        config=config,
    )

    if dry_run:
        logger.info("DRY RUN: Setup complete, verifying data loading...")
        datamodule.setup("fit")
        train_dl = datamodule.train_dataloader()
        batch = next(iter(train_dl))
        logger.info(f"Sample batch keys: {list(batch.keys())}")
        logger.info(f"Input shape: {batch['input_ids'].shape}")
        logger.info(f"Image shape: {batch['images'].shape}")
        logger.info("DRY RUN: Everything looks good!")
        return

    # Callbacks
    time_callback = TimeBudgetCallback(budget_seconds=time_budget)
    callbacks = [
        time_callback,
        LearningRateMonitor(logging_interval="step"),
        RichProgressBar(),
    ]

    # Trainer
    trainer = Trainer(
        accelerator=config["trainer"]["accelerator"],
        devices=config["trainer"]["devices"],
        num_nodes=config["trainer"]["num_nodes"],
        max_epochs=config["training"]["max_epochs"],
        accumulate_grad_batches=config["training"]["accumulate_grad_batches"],
        gradient_clip_val=config["training"]["gradient_clip_val"],
        precision=config["training"]["precision"],
        strategy=config["training"]["strategy"],
        val_check_interval=config["training"]["val_check_interval"],
        limit_val_batches=config["training"]["limit_val_batches"],
        log_every_n_steps=config["trainer"]["log_every_n_steps"],
        enable_checkpointing=False,
        enable_progress_bar=True,
        enable_model_summary=True,
        callbacks=callbacks,
        logger=False,  # No external logging for experiments
        fast_dev_run=False,
        deterministic=False,
        benchmark=True,
    )

    # Train
    logger.info("Starting training...")
    train_start = time.time()

    try:
        trainer.fit(model, datamodule)
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise

    training_seconds = time.time() - train_start

    # Evaluate
    logger.info("Evaluating...")
    val_loss = evaluate(trainer, model, datamodule)

    # Get training loss from last logged value
    train_loss = 0.0
    if hasattr(trainer, "callback_metrics"):
        train_loss = trainer.callback_metrics.get("train/loss_epoch",
                     trainer.callback_metrics.get("train/loss", 0.0))
        if isinstance(train_loss, torch.Tensor):
            train_loss = train_loss.item()

    # Memory stats
    peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024 if torch.cuda.is_available() else 0

    total_seconds = time.time() - t_start

    # Get current learning rate
    current_lr = LORA_LR
    if hasattr(trainer, "optimizers") and trainer.optimizers:
        opt = trainer.optimizers[0] if isinstance(trainer.optimizers, list) else trainer.optimizers
        if hasattr(opt, "param_groups"):
            current_lr = opt.param_groups[0]["lr"]

    # Print summary (this is the format the agent parses)
    print("\n---")
    print(f"val_loss:         {val_loss:.6f}")
    print(f"train_loss:       {train_loss:.6f}")
    print(f"training_seconds: {training_seconds:.1f}")
    print(f"total_seconds:    {total_seconds:.1f}")
    print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
    print(f"total_steps:      {trainer.global_step}")
    print(f"learning_rate:    {current_lr}")
    print(f"trainable_params: {trainable_params}")
    print(f"lora_rank:        {LORA_R}")
    print(f"batch_size_eff:   {BATCH_SIZE * ACCUMULATE_GRAD_BATCHES}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Autoresearch experiment runner")
    parser.add_argument("--budget", type=int, default=DEFAULT_TIME_BUDGET,
                        help=f"Time budget in seconds (default: {DEFAULT_TIME_BUDGET})")
    parser.add_argument("--dry-run", action="store_true",
                        help="Verify setup without training")
    args = parser.parse_args()

    run_experiment(time_budget=args.budget, dry_run=args.dry_run)
