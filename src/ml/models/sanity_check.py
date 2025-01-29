import torch
import torch.nn as nn

from parameters.parameter import DefaultParameters
from models.interface import NetInterface
from lightning.pytorch import LightningModule

from adjoint.adjoint import BasicAdjointMethod
from adjoint.integrator import BasicIntegrator

class Parameters(DefaultParameters): # default parameters for the model
    def __init__(self):
        super().__init__()
        self.lr = 0.025
        self.it = 4000
        self.batch_size = 12
        self.crit = nn.MSELoss()
        self.vcrit = nn.MSELoss()
        
class Network(NetInterface, LightningModule):
    def __init__(self, param: DefaultParameters):
        """method used to define our model parameters"""
        super().__init__(param)

        self.weight = nn.Parameter(torch.randn(1)) 
        self.dx = 0.1
        self.nu = nn.Parameter(torch.randn(1)) # trainable parameters
        
        self.integrator = BasicIntegrator(method='euler', tol=1e-3, n_steps=100)
        
        self.save_hyperparameters() # save hyper-parameters to self.hparams (auto-logged by W&B)

    def f(self, t, u, options):
        
        du_dx = torch.gradient(u, spacing=self.dx, edge_order=2, dim=-1)
        d2u_d2x = torch.gradient(du_dx, spacing=self.dx, edge_order=2, dim=-1)
        
        du_dt = self.weight * ( -u * du_dx + self.nu * d2u_d2x)
        
        return du_dt

    def forward(self, u):
        # batch, seq, channels, x [y,z]
        
        u_int = BasicAdjointMethod.apply(self.integrator, self.f, 0.0, 1.0, u)

        return u_int