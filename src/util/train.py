import os
import logging
from mura.schema import design, field, MISSING

import torch
import torch.nn as nn

from mura import lightning_run

# Set precision globally
torch.set_float32_matmul_precision('high')
logger = logging.getLogger(__name__)

# Structured configuration using Python classes
@design
class ModelConfig:
    name: str = "sanity_check_single"
    learning_rate: float = 1e-3
    crit = nn.MSELoss()
    vcrit = nn.MSELoss()


@design
class DataConfig:
    dataset_path: str = "./data"
    batch_size: int = 16
    val_batch_size: int = 1
    num_workers: int = 8
    downsample_factor: int = 1
    train_memory_length: int = 1
    train_predict_length: int = 1
    test_memory_length: int = 1
    test_predict_length: int = 1
    # augmentations: bool = False

@design
class TrainerConfig:
    max_steps: int = 10000
    log_freq: int = 1
    val_freq: int = 4 # steps
    save_freq: int = 400 # steps
    devices: int = 1
    accelerator: str = "auto"
    strategy: str = ""  # or "ddp", "deepspeed", "fsdp"
    precision: str = "16-mixed"

@design
class LoggingConfig:
    project: str = "delay-neural-operator"
    task_name: str = MISSING  # Must be provided
    run_name: str = MISSING  # Must be provided
    run_id: str = MISSING  # Must be provided
    version: list = field(default_factory = lambda: [0, 0, 0])  # Major, Minor, Patch
    base_path: str = "./run"
    run_path: str = ''
    version_file: str = "version.yml"
    notes: str = ""

@design
class RootConfig:
    seed: int = 42
    pytest: bool = False
    model : ModelConfig = ModelConfig()
    data : DataConfig = DataConfig()
    trainer : TrainerConfig = TrainerConfig()
    logging : LoggingConfig = LoggingConfig()


# ----------------------------
# Entry Point
# ----------------------------
if __name__ == "__main__":
    # Create base configuration
    base_config = RootConfig()
    lightning_run(base_config)