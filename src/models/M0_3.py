import torch
import torch.nn as nn

from dataclasses import dataclass

from models.interface import NetInterface
from lightning.pytorch import LightningModule

# from models.adjoint.integrator import FixedIntegrator

# from qg import config, QG

# from models.arch.cnn import PixelCNN

from models.arch.fno import PirateFNO
        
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
        
        self.fno = PirateFNO(1,1,self.lift_channels,param.fno_modes,param.fno_depth)
    

    def forward(self, u):
        return self.fno(u)