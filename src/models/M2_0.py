import torch
import torch.nn as nn
import torch.nn.functional as F

from dataclasses import dataclass

from models.interface import NetInterface
from lightning.pytorch import LightningModule

#### DENOISING (overcomplete) AE

# from models.adjoint.integrator import FixedIntegrator

# from qg import config, QG

from models.arch.util import time_vmap
from models.arch.AE import AE, ResBlock
from models.arch.fno import FNO2D


        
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
        self.res_per_layer = param.ae_res_per_layer
        
        latent_dim = self.lift_channels*(2**self.n_layers)
        self.ae = AE(1, lifted_dim=self.lift_channels, inter_dim=latent_dim, n_layer=self.n_layers, res_per_layer=self.res_per_layer)
        
        self.fno = FNO2D(1,1,self.lift_channels,param.fno_modes,param.fno_depth)
        
        self.enc = time_vmap(self.ae.encode)
        self.dec = time_vmap(self.ae.decode)
        
        self.resnet = nn.Sequential(
            *[ResBlock(latent_dim, latent_dim, kernel_size=1) for _ in range(self.n_layers-1)]
        )
        
        self.latent = time_vmap(self.resnet)
        
    def forward(self, u):
        # batch, seq, channels, x y
        u_hat = self.fno(u)
        enc = self.enc(u_hat)
        fwd = self.latent(enc)
        return self.dec(fwd)
    
    def reconstruction_loss(self, u):
        latent = self.enc(u)
        u_hat = self.dec(latent)
        return F.mse_loss(u_hat, u)
        

        