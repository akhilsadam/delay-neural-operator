import pytest
import torch
import logging

from util.train import RootConfig
from mura import lightning_run as run

logger = logging.getLogger(__name__)

def test_node_viscous_burgers_1d_data():
    config = RootConfig()
    config.logging.project = "pytest-delay-neural-operator"
    config.model.name = "adjoint_node_viscous_burgers"
    config.model.learning_rate = 1e-2
    config.data.dataset = "viscous_burgers_1d_data"
    config.data.batch_size = 16
    config.data.num_workers = 7
    config.data.train_memory_length = 1
    config.data.train_predict_length = 1
    config.data.test_memory_length = 1
    config.data.test_predict_length = 1
    config.logging.run_name = "nODE_viscous_burgers_1d_data"
    config.logging.task_name = ""
    config.trainer.max_steps = 400
    config.pytest = True  # Enable mode for testing

    run(config)

def test_ndde_discrete_delay2d():
    config = RootConfig()
    config.logging.project = "pytest-delay-neural-operator"
    config.model.name = "adjoint_ndde_delay2d"
    config.model.learning_rate = 1e-2
    config.data.dataset = "delay_2d_data"
    config.data.batch_size = 16
    config.data.num_workers = 7
    config.data.train_memory_length = 2
    config.data.train_predict_length = 1
    config.data.test_memory_length = 2
    config.data.test_predict_length = 1
    config.logging.run_name = "nDDE_delay_2d_data"
    config.logging.task_name = ""
    config.trainer.max_steps = 400
    config.pytest = True  # Enable mode for testing

    run(config)