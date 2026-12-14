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
from models.arch.AE import AE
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
        self.res_per_layer = param.ae_res_per_layer
        
        latent_dim = self.lift_channels*(2**self.n_layers) // config.model.memory_length
        
        self.ae = AE(1, lifted_dim=self.lift_channels, inter_dim=latent_dim, n_layer=self.n_layers, res_per_layer=self.res_per_layer)
        
        self.fno = Temporal_FNO2D(
            latent_dim * config.model.memory_length,
            latent_dim * config.model.predict_length,
            self.lift_channels,
            param.fno_modes,
            param.fno_depth)
        
        self.enc = time_vmap(self.ae.encode)
        self.dec = time_vmap(self.ae.decode)

    def forward(self, u):
        # batch, seq, channels, x y
        enc = self.enc(u)
        fwd = self.fno(enc)
        return self.dec(fwd)
    
    def reconstruction_loss(self, u):
        u = u[:,-1:,...] # just one timestep to save memory
        latent = self.enc(u)
        u_hat = self.dec(latent)
        return F.mse_loss(u_hat, u)
        

        