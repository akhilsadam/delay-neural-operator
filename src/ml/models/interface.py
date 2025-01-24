import torch
import torch.nn as nn
from torch.optim import Adam
from lightning.pytorch import LightningModule

from parameters.parameter import DefaultParameters
import models.loss as losses

class NetInterface(LightningModule):
    def __init__(self, param: DefaultParameters):
        """method used to define our model parameters"""
        super().__init__()
        self.param = param
        
        # find loss
        if isinstance(param.crit,tuple):
            self.param.crit = losses.loss_types[param.crit[0]](param.crit[1])
        if isinstance(param.vcrit,tuple):
            self.param.vcrit = losses.loss_types[param.vcrit[0]](param.vcrit[1])

    def training_step(self, batch, batch_idx):
        x = batch
        x_hat = self(x)
        loss = self.param.crit(x_hat, x)
        # Log loss and metric
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x = batch
        x_hat = self(x)
        loss = self.param.vcrit(x_hat, x) / self.param.vcrit(x, torch.mean(x, dim=(-1,-2), keepdim=True))
        # Log loss and metric
        self.log("valid_loss", loss)
        return torch.stack([x_hat - x, x], dim=1)
    
    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x = batch
        x_hat = self(x)
        return torch.stack([x_hat - x, x], dim=1)

    def configure_optimizers(self):
        """defines model optimizer"""
        return Adam(self.parameters(), lr=self.param.lr)
    
    def compressor(self, x):
        return self.model.compressor(x)
    
    def decompressor(self, x, *args, **kwargs):
        return self.model.decompressor(x, *args, **kwargs)
    
    def latent_vectors(self, batch, batch_idx, dataloader_idx=0):
        x = batch
        z = self.compressor(x)
        return z
    
    def reco_vectors(self, batch, batch_idx, dataloader_idx=0):
        x = batch
        return self(x)