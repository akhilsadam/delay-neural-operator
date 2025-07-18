import torch
import torch.nn as nn

from dataclasses import dataclass

from models.interface import NetInterface
from lightning.pytorch import LightningModule

from models.adjoint.integrator import FixedIntegrator

# from qg import config, QG

# from models.arch.cnn import PixelCNN

from models.arch.fno import Temporal_FNO2D
        
class Network(NetInterface, LightningModule):
    def __init__(self, config):
        """method used to define our model parameters"""
        super().__init__(config)
        param = config.model


        self.n_steps = param.model_steps
        self.img_size = param.img_size
        self.n_layers = param.n_layers
        self.lift_channels = param.lift_channels
        self.activation = param.activation
        
        self.n_steps = param.fno_depth
        self.fno = Temporal_FNO2D(config.model.memory_length,config.model.predict_length,self.lift_channels,param.fno_modes,2)
        
        assert config.model.predict_length == 1
        
        self.delta_t = 1.0
        self.dt = self.delta_t / self.n_steps  # time step size
        self.adjoint = FixedIntegrator('DiscreteMZAdjointMethod', method='euler')
        
        self.time = torch.randn(1) * 0.0
        
        # how to really fix
        # https://arxiv.org/pdf/2006.11421
        for p in self.parameters():
            p.register_hook(lambda grad: torch.clamp(grad, -1.0, 1.0))
        
        
        
    def f(self, t, u):
        u_next_model = self.fno(u)
        du_dt = (u_next_model - u[:,-1:,...]) / self.dt  # compute finite difference
        
        return du_dt

    def forward(self, u):
        # batch, seq, channels, x [y,z]
        self.time = self.time.to(u.device)

        u_int = self.adjoint(self.f, self.time, self.dt, self.n_steps, u) # single step forward

        return u_int[:,-1:, ...]  # return the last time step only
        
        
        # for _ in range(self.n_steps):
        #      u = self.fno(u)
             
        # return u