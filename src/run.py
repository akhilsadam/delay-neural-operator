from util.train import RootConfig
from mura import lightning_run as run



config = RootConfig()
config.logging.project = "qg-delay-neural-operator"
config.data.dataset = "decaying_qg_turbulence"

config.data.num_workers = 7
config.data.train_memory_length = 1
config.data.train_predict_length = 1
config.data.test_memory_length = 1
config.data.test_predict_length = 1
config.logging.run_name = "FNO_surrogate_m1" #"simple_closure"
config.logging.task_name = "qg-nODE"
config.model.name = "M1_0" #"simple_node"

config.model.learning_rate = 1e-3
config.data.batch_size = 16
config.trainer.max_steps = 4000
config.trainer.devices = 1

config.model.sim_time = 400
config.model.sim_batch = 30
config.model.data_wavenumbers = [5, 16] # [10.0,32.0]

config.model.model_steps = 10
config.model.sim_steps = 1000
config.model.dt = 1e-3

config.model.img_size = 512
config.data.downsample_factor = 1
config.model.n_layers = 3
config.model.lift_channels = 64
config.model.activation = 'leaky'
config.model.fno_modes = 16
config.model.fno_depth = 6

run(config)