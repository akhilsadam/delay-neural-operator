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

        self.dx = 1/99.0 # spatial resolution
        self.nu = nn.Parameter(torch.randn(1) * 0.01) # trainable parameters
        self.weight = nn.Parameter(torch.randn(1) * 0.01) # trainable parameters
        
        self.time = torch.randn(1) * 0.0

        self.adjoint = FixedIntegrator('BasicAdjointMethod', method='euler')

        # self.save_hyperparameters() # save hyper-parameters to self.hparams (auto-logged by W&B)

    def f(self, t, u):
        
        du_dx = torch.gradient(u, edge_order=2, dim=-1)[0] / self.dx
        d2u_d2x = torch.gradient(du_dx, edge_order=2, dim=-1)[0] / self.dx
        
        du_dt = ( -u * du_dx * self.weight + self.nu * d2u_d2x)
        
        return du_dt

    def forward(self, u):
        # batch, seq, channels, x [y,z]
        self.time = self.time.to(u.device)

        u_int = self.adjoint(self.f, self.time, 0.001, 10, u[:,-1:,...]) # single step forward

        return u_int
    
    def asserts(self):
        # asserts to check if training succeeded
        # self.weight close to 1
        # self.nu close to 0.001
        print(f"Weight: {self.weight.item()}, Nu: {self.nu.item()}")
        assert torch.isclose(self.weight, torch.tensor(1.0), atol=0.001), f"Weight is not close to 1, got {self.weight.item()}"
        assert torch.isclose(self.nu, torch.tensor(0.001), atol=0.0001), f"Nu is not close to 0.001, got {self.nu.item()}"