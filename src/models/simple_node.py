import torch
import torch.nn as nn

from dataclasses import dataclass

from models.interface import NetInterface
from lightning.pytorch import LightningModule

from models.adjoint.integrator import FixedIntegrator

from qg import config, QG

from models.arch.cnn import PixelCNN, stabilize

        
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
        
        self.delta_t = 1.0
        self.dt = self.delta_t / self.n_steps  # time step size
        self.adjoint = FixedIntegrator('BasicAdjointMethod', method='euler')
        
        self.time = torch.randn(1) * 0.0
        
        
        #### set up QG model
        _config = config()
        _config.logging.task_name = ""
        _config.logging.run_name = ""
        _config.forcing = None
        _config.grid.Nx = self.img_size
        _config.grid.Ny = self.img_size
        _config.time.dt = self.dt
        
        self.qg = QG(_config)
        
        #### set up SGS closure model
        self.cnn = PixelCNN(
            in_channels=1,
            cond_channels=1,
            lift_channels=self.lift_channels,
            n_layers=self.n_layers,
            k=3,
            activation=self.activation,
            factor=2
        )

    def f(self, t, u):
        u_next_model = self.qg.nn_step(u)
        fd_model = (u_next_model - u[:,-1:,...]) / self.dt  # compute finite difference
        # print("fd_model shape:", fd_model.shape, u.shape)
        du_dt = self.cnn(fd_model, u[:,-1:,...])  # apply closure model
        
        # print max, min, mean of du_dt
        print("du_dt max:", du_dt.max().item(), "min:", du_dt.min().item(), "mean:", du_dt.mean().item())
        
        return stabilize(du_dt, 10) # clamp to [-10, 10] to stabilize training

    def forward(self, u):
        # batch, seq, channels, x [y,z]
        self.time = self.time.to(u.device)

        u_int = self.adjoint(self.f, self.time, self.dt, self.n_steps, u[:,-1:,...]) # single step forward

        return u_int
    
    def f_unclosed(self, t, u):
        u_next_model = self.qg.nn_step(u)
        fd_model = (u_next_model - u[:,-1:,...]) / self.dt  # compute finite difference
        return fd_model

    def unclosed(self, u):
        # batch, seq, channels, x [y,z]
        self.time = self.time.to(u.device)

        u_int = self.adjoint(self.f_unclosed, self.time, self.dt, self.n_steps, u[:,-1:,...]) # single step forward

        return u_int