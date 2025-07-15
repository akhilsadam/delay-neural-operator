import torch
import torch.nn as nn

from dataclasses import dataclass

from models.interface import NetInterface
from lightning.pytorch import LightningModule

from models.adjoint.integrator import FixedIntegrator

from qg import config, QG

from models.arch.cnn import PixelCNN

        
class Network(NetInterface, LightningModule):
    def __init__(self, param):
        """method used to define our model parameters"""
        super().__init__(param)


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
        
        du_dt = self.cnn(fd_model, u[:,-1:,...])  # apply closure model
        
        return du_dt

    def forward(self, u):
        # batch, seq, channels, x [y,z]
        self.time = self.time.to(u.device)

        u_int = self.adjoint(self.f, self.time, self.dt, self.n_steps, u[:,-1:,...]) # single step forward

        return u_int