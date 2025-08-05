import torch
import torch.nn as nn

from dataclasses import dataclass

from models.interface import NetInterface
from lightning.pytorch import LightningModule

from models.adjoint.integrator import FixedIntegrator

# @dataclass
# class Parameters:
#     learning_rate = 1e-3
#     crit = nn.MSELoss()
#     vcrit = nn.MSELoss()
        
class Network(NetInterface, LightningModule):
    def __init__(self, config):
        """method used to define our model parameters"""
        super().__init__(config)
        param = config.model

        self.c = nn.Parameter(torch.randn(1) * 0.01) # trainable parameters
        self.R = nn.Parameter(torch.randn(1) * 0.01) # trainable parameters
        
        self.time = torch.randn(1) * 0.0

        self.adjoint = FixedIntegrator('DiscreteMZAdjointMethod', method='euler')

        # self.save_hyperparameters() # save hyper-parameters to self.hparams (auto-logged by W&B)

    def f(self, t, u_stack):
        u = u_stack[:,-1:,...]  # Get the last time step
        u_past = u_stack[:,-2:-1,...]  # Get the past time step
        
        w = u.shape[-1] # width of the spatial dimension
        
        du_dx, du_dy = torch.gradient(u*w, dim=(-2,-1), edge_order=2)
        
        rot_u_past = torch.stack([u_past[:,:,1], -u_past[:,:,0]], dim=2)  # Rotate u_past by 90 degrees
        
        du_dt =  - self.c*(u[:,:,0:1].repeat(1,1,2,1,1) * du_dx) - self.c*(u[:,:,1:].repeat(1,1,2,1,1) * du_dy) \
            + self.R * rot_u_past

        return du_dt

    def forward(self, u):
        # batch, seq, channels, x [y,z]
        self.time = self.time.to(u.device)

        u_int = self.adjoint(self.f, self.time, 0.002, 100, u) # single step forward

        return u_int[:,-1:, ...]  # return the last time step
    
    def asserts(self):
        # asserts to check if training succeeded
        # self.weight close to 1
        # self.nu close to 0.001
        print(f"R: {self.R.item()}, c: {self.c.item()}")
        assert torch.isclose(self.R, torch.tensor(0.8), atol=0.001), f"R is not close, got {self.R.item()}"
        assert torch.isclose(self.c, torch.tensor(0.2), atol=0.001), f"c is not close, got {self.c.item()}"