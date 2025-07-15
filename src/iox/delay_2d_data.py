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

delay_2d_path = os.path.join(cache_path, 'delay_2d_data.npy')

def delay_2d_data(param, dataloader_kwargs, run_path, w=256, T=25.0, R=0.8, c=0.2):
    def generate_data():

        # Define the domain
        x = (torch.arange(-w//2, w//2)/w)[:,None]
        y = (torch.arange(-w//2, w//2)/w)[None,:]

        # Define the initial condition
        ux = 0.1*torch.sin(2 * torch.pi * x) * torch.sin(2 * torch.pi * y) * torch.exp(-0.5 * x**2)  # Initial condition
        uy = 0.1*torch.cos(4 * torch.pi * x) * torch.cos(2 * torch.pi * y) * torch.exp(-0.5 * y**2)  # Initial condition
        
        ux = ux[None, None, None, :, :]  # Add batch, time, channel dimensions
        uy = uy[None, None, None, :, :]  # Add batch, time, channel dimensions
        u0 = torch.cat([ux, uy], dim=2).repeat(1,2,1,1,1)  # Combine u_x and u_y into a single tensor
        

        # solve with RK45

        @torch.compile
        def f(t, u_stack):
            u = u_stack[:,-1:,...]  # Get the last time step
            u_past = u_stack[:,-2:-1,...]  # Get the past time step
            
            du_dx, du_dy = torch.gradient(u*w, dim=(-2,-1), edge_order=2)
            
            rot_u_past = torch.stack([u_past[:,:,1], -u_past[:,:,0]], dim=2)  # Rotate u_past by 90 degrees
            
            du_dt =  - c*(u[:,:,0:1].repeat(1,1,2,1,1) * du_dx) - c*(u[:,:,1:].repeat(1,1,2,1,1) * du_dy) \
                + R * rot_u_past

            return du_dt
        
        # euler timestepping
        save_time = 0.2
        dt = 0.002
        n_steps = int(T // save_time)
        n_save = int(save_time // dt)
        t = torch.arange(0, T, dt)
        
        u_stack = u0  # Initialize the stack with the initial condition
        
        for i in tqdm(range(n_steps)):
            u = u_stack[:,-2:]
            
            for j in range(n_save):
                du_dt = f(None, u)
                u_past = u[:,-1:]
                u = torch.cat([u_past, u_past + du_dt * dt],dim=1)
                
            u_stack = torch.cat([u_stack, u[:,-1:]], dim=1)

        # save the solution into three sets of train, infer, and test
        y = u_stack
        print(y.shape)
        
        # np.save('train.npy', y[:nt//3, None, :])
        # np.save('test.npy', y[nt//3:2*nt//3, None, :])
        # np.save('infer.npy', y[2*nt//3:, None, :])
        
        np.save(delay_2d_path, y.cpu().numpy())
        
        draw.mp4(os.path.join(cache_path,'delay_2d_data.mp4'), y.permute(1,0,2,3,4).cpu().numpy(), triplet=True)
        
        
        return y
        
        
    if not os.path.exists(delay_2d_path):
        y = generate_data()
    else:
        y = torch.from_numpy(np.load(delay_2d_path)).to(torch.float32)
    
    y = y.to(torch.float32)  # Convert to torch tensor
    nt = y.shape[1]  # Number of time steps
    data = y[:, :nt//3,...], y[:, nt//3:2*nt//3, ...], y[:, 2*nt//3:,...]
    print(data[0].shape, data[1].shape, data[2].shape)
    
    return load_data(data, **dataloader_kwargs)
    