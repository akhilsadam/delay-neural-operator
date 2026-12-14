from util.train import RootConfig
from mura import lightning_run as run



config = RootConfig()
config.logging.project = "qg-delay-neural-operator"
config.data.dataset = "easy_qg_turbulence"

config.data.num_workers = 4

config.logging.run_name = "ae_latent_temporal_fno_m1_3" #"simple_closure"
config.logging.task_name = "qg-nODE"
config.model.name = "M1_3" #"simple_node"

# config.model.load_from = '/projects/ml_scope/Students/a1744874/nODE/delay-neural-operator/run/00000_qg-nODE/00324_ae_latent_temporal_fno_m1_2/checkpoints/324-step=12000.ckpt'
# config.model.load_from = '/projects/ml_scope/Students/a1744874/nODE/delay-neural-operator/run/00000_qg-nODE/00354_ae_latent_fno_m1_1/checkpoints/354-step=4000.ckpt'

config.model.learning_rate = 5e-5
config.model.lambda_reco = 5.0
config.data.batch_size = 16
config.trainer.max_steps = 16000
config.trainer.devices = 1

config.model.sim_time = 400
config.model.sim_batch = 100 #30
config.model.data_wavenumbers = [2,4] #[5, 16] # [10.0,32.0]

config.model.model_steps = 10
config.model.sim_steps = 1000
config.model.dt = 1e-3

config.model.img_size = 128 #512
config.data.downsample_factor = 1
config.model.n_layers = 3
config.model.lift_channels = 64
config.model.activation = 'sine' # 'leaky'
config.model.fno_modes = 16
config.model.fno_depth = 3
config.model.ae_res_per_layer = 0

config.model.memory_length = 4
config.model.predict_length = 1
config.model.train_ar_freq = -1 # every 4 train steps, do a longer 4x prediction
config.model.train_ar_predict_steps = -1

run(config)