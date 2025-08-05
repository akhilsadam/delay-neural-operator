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
        
        self.fno = Temporal_FNO2D(config.model.memory_length,config.model.predict_length,self.lift_channels,param.fno_modes,param.fno_depth)
        
        # self.delta_t = 1.0
        # self.dt = self.delta_t / self.n_steps  # time step size
        # self.adjoint = FixedIntegrator('BasicAdjointMethod', method='euler')
        
        # self.time = torch.randn(1) * 0.0


    # def f(self, t, u):
    #     u_next_model = self.qg.nn_step(u)
    #     fd_model = (u_next_model - u[:,-1:,...]) / self.dt  # compute finite difference
        
    #     du_dt = self.cnn(fd_model, u[:,-1:,...])  # apply closure model
        
    #     return du_dt

    def forward(self, u):
        # batch, seq, channels, x y

        return self.fno(u)