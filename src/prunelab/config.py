"""Experimental constants and runner limits, all in one place."""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------- data
DATASET = "c10"
NUM_CLASSES = 10
N_TRAIN_FULL = 50_000
N_TEST_FULL = 10_000
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
CROP_PADDING = 4  # zero padding in pixel space, then random 32x32 crop

# ---------------------------------------------------------------- model
ARCH = "vgg16"
VGG16_CFG = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512]
INPUT_SHAPE = (1, 3, 32, 32)

# ---------------------------------------------------------------- training
BATCH_SIZE = 128
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4
EVAL_BATCH_SIZE = 1000
LR_GAMMA = 0.1
STEP_MILESTONE_FRACS = (0.5, 0.75)  # base: 80/120 of 160 == 0.5/0.75

BASE_EPOCHS = 160
BASE_LR = 0.1
FT_EPOCHS = 40
FTSMALL_LR = 0.001
FTLARGE_MAX_LR = 0.1
FTLARGE_PCT_START = 0.3
FTLARGE_DIV_FACTOR = 25.0
FTLARGE_FINAL_DIV_FACTOR = 1e4
SCRATCH_EPOCHS = 160
SCRATCH_LR = 0.1
SCRATCH_B_BASE_EPOCHS = 160
SCRATCH_B_CAP = 320

EVAL_EVERY = 5        # test acc logged every 5th epoch + final epoch (never used for decisions)
CKPT_EVERY = 5        # last.pt every 5 epochs (+ LR milestones, PAUSE, SIGTERM)

FTREWIND_EPOCHS = 160   # FT-rewind-160: inherited weights + the Scratch-E schedule (LR 0.1, x0.1 at 80/120)

CONDITIONS = ("base", "ftsmall", "ftlarge", "scrE", "scrB", "ftrw160")

# ---------------------------------------------------------------- pruning
STRUCT_RATIOS = (30, 50, 70)          # % of filters removed per conv layer (uniform)
UNSTRUCT_SPARSITIES = (50, 80, 95)    # % of conv+linear weights removed (global magnitude)
STRUCT_CONDITIONS = ("ftsmall", "ftlarge", "scrE", "scrB")
UNSTRUCT_CONDITIONS = ("ftsmall", "ftlarge", "scrE")   # unstructured scrB is added separately (tier C)

# ---------------------------------------------------------------- seeds
CORE_SEEDS = (0, 1)
TIER_C_SEED = 2
# Seed 2 was added later for the unstructured cells (FT-small, FT-large, Scratch-E): first 95% to see how
# often the collapse happens, then 50/80% so every unstructured cell has 3 seeds.
# Unstructured Scratch-B (tier C) runs for these seeds:
TIER_C_SEED2_UNSTRUCT = (95, 50, 80)
TIER_C_UNSTRUCT_SCRB_SEEDS = (0, 1, 2)

# ---------------------------------------------------------------- extension: layer-wise pruning (tier D)
# Control experiment for the 95% layer collapse. "ul" = unstructured, layer-wise
# L1 magnitude pruning: every conv and linear layer keeps the same fraction (1 - s) of its own weights,
# instead of one global threshold. Same conditions/hyper-parameters as "un". Reported separately (T6/F7).
LAYERWISE_SPARSITIES = (95,)
LAYERWISE_SEEDS = (0, 1, 2)
LAYERWISE_CONDITIONS = ("ftsmall", "ftlarge", "scrE")

# ---------------------------------------------------------------- post-hoc follow-ups (tier E)
# Added after the main results: (1) layer-wise 95% Scratch-B (same Scratch-B rule as
# every other cell); (2) condition "ftrw160" (FT-rewind-160): literal LR rewinding, i.e. the inherited pruned
# weights trained with exactly the Scratch-E schedule, so the starting weights are the only difference to scrE.
TIER_E_SEEDS = (0, 1, 2)
TIER_E_LAYERWISE_CONDITIONS = ("scrB",)
FTREWIND_STRUCT_RATIOS = (30, 50, 70)
FTREWIND_LAYERWISE_SPARSITIES = (95,)
CUDNN_BENCHMARK = True

# ---------------------------------------------------------------- deployment
CALIB_BATCHES = 32
CALIB_BATCH_SIZE = 128
LAT_WARMUP = 100
LAT_ITERS = 500
LAT_PASSES = 2
LAT_THREADS = 1   # N fixed for all models and recorded in deploy.csv
GZIP_LEVEL = 6   # gzip default; level 9 took ~50 s per sparse VGG-16 for ~5% smaller output

# ---------------------------------------------------------------- sanity checks
BASELINE_ACC_RANGE = (92.5, 94.5)   # final test acc of the VGG-16 baseline; outside -> stop

# ---------------------------------------------------------------- runner
JOB_TIME_BUDGET_H = 11.0
SAFETY_MARGIN_MIN = 20
PAUSE_MIN_LOOKAHEAD_S = 5 * 60   # max(epoch_time*1.5, 5 min)
PAUSE_EPOCH_FACTOR = 1.5
MIN_USEFUL_START_S = 30 * 60     # start a non-fitting run only if >= this much time is left
MAX_WORKING_FILES = 450
MAX_WORKING_BYTES = 15 * 1024**3
FILES_PER_RUN_EST = 8
BYTES_PER_RUN_EST = 200 * 1024**2  # final.pt + last.pt (model+momentum) upper bound for VGG-16

MARKER_NAME = "prunelab_job_marker.json"

# Default seconds/epoch guesses until timing.json exists (T4, AMP); replaced after J00/J01.
DEFAULT_SEC_PER_EPOCH_FULL = 15.0
DEFAULT_SEC_PER_EVAL = 1.0


def on_kaggle() -> bool:
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or Path("/kaggle/working").is_dir()


def default_data_dir() -> Path:
    env = os.environ.get("PRUNELAB_DATA_DIR")
    if env:
        return Path(env)
    if on_kaggle():
        return Path("/tmp/data")
    return Path.home() / ".cache" / "prunelab" / "data"
