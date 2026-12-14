import torch
import torch.nn as nn
from torch.optim import Adam
from lightning.pytorch import LightningModule

from tqdm import tqdm

import models.loss as losses

class NetInterface(LightningModule):
    def __init__(self, config):
        """method used to define our model parameters"""
        super().__init__()
        self.param = config.model
        param = self.param
        self.config = config
        
        # find loss
        if isinstance(param.crit,tuple):
            self.param.crit = losses.loss_types[param.crit[0]](param.crit[1])
        if isinstance(param.vcrit,tuple):
            self.param.vcrit = losses.loss_types[param.vcrit[0]](param.vcrit[1])

        self.lambda_reco = param.lambda_reco if hasattr(param, 'lambda_reco') else 1.0

    # @torch.compile
    def training_step(self, batch, batch_idx):
        
        if self.param.ar_training:
            x, y_all = batch
            y = y_all[:,:self.param.predict_length,...]
        else:
            x, y = batch
            
        y_hat = self(x)
        scale = self.param.vcrit(y, torch.mean(y, dim=tuple(list(range(2,len(x.shape)))), keepdim=True).expand_as(y))
        loss = self.param.crit(y_hat, y) / scale
        # Log loss and metric
        self.log("train_loss", loss.item(), on_step=True, on_epoch=False, prog_bar=True)
        
        if hasattr(self, 'reconstruction_loss'):
            reco_loss = self.reconstruction_loss(x)
            self.log("ae_reco_loss", reco_loss.item(), on_step=True, on_epoch=False, prog_bar=True)
            loss = loss + self.lambda_reco * reco_loss
        
        if self.param.ar_training and batch_idx % self.param.train_ar_freq ==0 :
            # now repeat self.param.train_ar_predict_steps
            predict = self.param.predict_length
            memory = self.param.memory_length
            
            pscale = self.param.vcrit(y, x[:,-1:,...].expand_as(y)) * self.param.train_ar_predict_steps
            
            
            ar_loss = 0.0
            for i in range(self.param.train_ar_predict_steps):
                y_hat = self(x)
                y_true = y_all[:,i*predict:(i+1)*predict,...]
                # ar_loss = ar_loss + self.param.crit(y_hat, y_true) / scale
                lz = self.param.crit(y_hat, y_true) / pscale
                ar_loss = ar_loss + lz
                # ar_loss += lz.item()
                # lz.backward(retain_graph=True) # break gradient to save memory
                                
                                
                if memory == predict:
                    x = y_hat
                else:
                    x = torch.cat([x[:,-(memory-predict):,...],y_hat], dim=1)  # append prediction to input sequence in time
                    
                # x = x.detach()
                # x.requires_grad_() # break gradient to save memory
        
            self.log("autoregressive_train_loss", ar_loss.item(), on_step=True, on_epoch=False, prog_bar=True)
            loss = loss + ar_loss

        return loss

    # @torch.compile
    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        # print(y_hat.shape, y.shape, x.shape)
        loss = self.param.vcrit(y_hat, y) 
        vloss = loss / self.param.vcrit(y, torch.mean(y, dim=tuple(list(range(2,len(x.shape)))), keepdim=True).expand_as(y))
        oloss = loss / self.param.vcrit(y, x[:,-1:,...].expand_as(y))
        # Log loss and metric
        self.log("valid_loss", vloss.item(), on_step=True, on_epoch=False, prog_bar=True)
        self.log("persistence_loss", oloss.item(), on_step=True, on_epoch=False, prog_bar=True)
        
        return torch.stack([y_hat - y, y], dim=1)
    
    # @torch.compile
    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x, y = batch
        x = x.contiguous()
        y_hat = self(x)
        if hasattr(self, 'unclosed'):
            y_hat_base = self.unclosed(x)
            return torch.stack([y, y_hat, y_hat_base, y_hat - y, y_hat - y_hat_base], dim=2)
        return torch.stack([y, y_hat, y_hat - y, y_hat - x[:,-1:,...]], dim=2) # B T Y C H W
    
    # @torch.compile
    def ar_predict(self, full_seq):
        memory = self.param.memory_length
        predict = self.param.predict_length
        assert memory >= predict 
        
        B = self.config.data.batch_size
        full_seq = full_seq[:B]
        full_seq = full_seq.to(self.device)  # ensure full_seq is on the correct device
        
        with torch.no_grad():
            x = full_seq[:, :memory, ...]
            x_data = full_seq[:, memory:memory+predict, ...]  # data to match
            pred_seq = []
            self.eval()
            
            
            for i in tqdm(range(0, full_seq.shape[1]-memory-predict+1, predict)):
                y = self.predict_step((x, x_data), i, 0)
                
                if memory == predict:
                    x = y[:,:,1,...]
                else:
                    x = torch.cat([x[:,-(memory-predict):,...],y[:,:,1, ...]], dim=1)  # append prediction to input sequence in time
                x_data = full_seq[:, i+memory:i+memory+predict, ...]  # update data to match
                
                y[y.isnan()] = 0
                y[y.isinf()] = 0
                pred_seq.append(y)
                
                torch.cuda.empty_cache()
        
            pred_seq = torch.cat(pred_seq, dim=1) # cat in time, B T Y C H W
        return pred_seq 

    def configure_optimizers(self):
        """defines model optimizer"""
        return Adam(self.parameters(), lr=self.param.learning_rate)
    