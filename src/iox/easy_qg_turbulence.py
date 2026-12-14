# from functools import lru_cache
import os
import torch
import numpy as np
from tqdm import tqdm
from iox.load import load_data
import jpcm.draw as draw

current_path = os.path.dirname(os.path.abspath(__file__))
cache_path = os.path.join(current_path, 'cache')
os.makedirs(cache_path, exist_ok=True)

save_path = os.path.join(cache_path, 'easy_qg_turbulence_data.npy')

def easy_qg_turbulence_data(param, dataloader_kwargs, run_path):
    def generate_data():
        
        from qg import config, QG


        _config = config()
        _config.logging.task_name = "data_generation_easy_qg_turbulence"
        _config.logging.run_name = ""
        _config.forcing = None
        _config.grid.Nx = 128 # param.img_size
        _config.grid.Ny = 128 # param.img_size
        _config.pde.nu = 1e-5 # RE
        _config.ic.wavenumbers = [1, 3] # param.data_wavenumbers
        _config.time.dt = 1e-2 # param.dt
        _config.time.save_rate = 1000 # param.sim_steps
        _config.time.T = 400 # param.sim_time
        _config.ic.n_batch = 100 # param.sim_batch
        
        # one frame is every 20s?
        
        qg = QG(_config)
        y = qg.solve(save_path=cache_path, name='easy_qg_turbulence_data')[:,:,0:1,...] # only vorticity
                
        return y
        
        
    if not os.path.exists(save_path):
        y = generate_data()
    else:
        y = torch.from_numpy(np.load(save_path)).to(torch.float32)[:,:,0:1,...] # only vorticity
    
    
    y = y.to(torch.float32)  # Convert to torch tensor
    # nt = y.shape[1]  # Number of time steps
   # data = y[:, 50:nt//2 + 50,...], y[:, nt//2 + 50:, ...], y[:, nt//2 + 50:,...]
   
    nb = y.shape[0]  # Number of batches
    data = y[:nb//2, :,...], y[nb//2:, :, ...], y[nb//2:, 5:,...]
   
    print(data[0].shape, data[1].shape, data[2].shape)
    
    return load_data(data, **dataloader_kwargs)
    