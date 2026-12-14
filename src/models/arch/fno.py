import torch
import torch.nn as nn
import torch.nn.functional as F

from .act import act as activation_functions
from .util import *
from .blocks import Conv2d

from .spectral_conv import *

class FNOBlock(nn.Module):
    def __init__(self, channels, modes1, modes2):
        super().__init__()
        self.spectral_conv = SpectralConv2d(channels, channels, modes1, modes2)
        self.conv = Conv2d(channels, channels, kernel_size=1)
        # self.norm = nn.InstanceNorm2d(channels)
        
    def forward(self, x):
        # Spectral path
        x_spec = self.spectral_conv(x)
        # Spatial path
        x_conv = self.conv(x)
        # Combine and activate
        return F.gelu(x_spec + x_conv)

class FNO2D(nn.Module):
    def __init__(self, input_channels, output_channels,
                 hidden_channels=32, modes1=16, modes2=16, depth=4):
        super().__init__()
        self.in_channels = input_channels
        self.out_channels = output_channels
        
        # Input projection (handles BTCHW format)
        lift = nn.Conv2d(input_channels, hidden_channels, kernel_size=7, padding='same', padding_mode='circular')
        
        # Fourier neural operator blocks
        fno_blocks = [
            FNOBlock(hidden_channels, modes1, modes2) 
            for _ in range(depth)
        ]
        
        # Output projection
        project = [
            nn.Conv2d(hidden_channels, hidden_channels * 4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels * 4, output_channels, kernel_size=1)
        ]
        
        self.fwd = nn.Sequential(
            lift,
            *fno_blocks,
            *project
        )
        
        self.model = time_vmap(self.fwd)
        
    def forward(self,x):
        return self.model(x) + x

class Temporal_FNO2D(nn.Module):
    def __init__(self, input_channels, output_channels,
                 hidden_channels=32, modes1=16, modes2=16, depth=4):
        super().__init__()
        self.in_channels = input_channels
        self.out_channels = output_channels
        
        # Input projection (handles BTCHW format)
        lift = Conv2d(input_channels, hidden_channels, kernel_size=7)
        
        # Fourier neural operator blocks
        fno_blocks = [
            FNOBlock(hidden_channels, modes1, modes2) 
            for _ in range(depth)
        ]
        
        # Output projection
        project = [
            # Conv2d(hidden_channels, hidden_channels * 4, kernel_size=1, activation='gelu'),
            Conv2d(hidden_channels, output_channels, kernel_size=1)
        ]
        
        self.fwd = nn.Sequential(
            lift,
            *fno_blocks,
            *project
        )
        
        self.model = channel_vmap(self.fwd)
        
    def forward(self,x):
        return self.model(x)

# https://arxiv.org/abs/2306.10619
class ReFNOBlock(nn.Module):
    def __init__(self, channels, modes1, modes2, activation):
        super().__init__()
        self.spectral_conv = NLSpectralConv2d(channels, modes1, modes2, activation)
        self.conv = nn.Sequential(
            Conv2d(channels, channels, kernel_size=1),
            activation_functions[activation](),
            Conv2d(channels, channels, kernel_size=1),
        )
        
    def forward(self, x):
        x_conv = self.conv(x)
        x_spec = self.spectral_conv(x_conv)
        return x + x_spec

## less memory version
class reFNOBlock2(nn.Module):
    def __init__(self, channels, modes1, modes2, activation):
        super().__init__()
        self.spectral_conv = NLSpectralConvReduced2d(channels, modes1, modes2, activation)
        self.conv = nn.Sequential(
            Conv2d(channels, channels, kernel_size=1),
            activation_functions[activation]()
        )
        
    def forward(self, x):
        x_conv = self.conv(x)
        x_spec = self.spectral_conv(x_conv)
        return x + x_spec

class ReFNO2D(nn.Module):
    def __init__(self, input_channels, output_channels,
                 hidden_channels=32, modes1=16, modes2=16, depth=4, activation='gelu', block_type=ReFNOBlock):
        super().__init__()
        self.in_channels = input_channels
        self.out_channels = output_channels
        
        # Input projection (handles BTCHW format)
        lift = nn.Conv2d(input_channels, hidden_channels, kernel_size=7, padding='same', padding_mode='circular')
        
        # Fourier neural operator blocks
        fno_blocks = [
            block_type(hidden_channels, modes1, modes2, activation=activation) for _ in range(depth)
        ]
        
        # Output projection
        project = [
            nn.Conv2d(hidden_channels, output_channels, kernel_size=1)
        ]
        
        self.fwd = nn.Sequential(
            lift,
            *fno_blocks,
            *project
        )
        
        self.model = time_vmap(self.fwd)
        
    def forward(self, x):
        return self.model(x) + x

class FNOBlockN(nn.Module):
    def __init__(self, channels, modes1, modes2):
        super().__init__()
        self.spectral_conv = SpectralConv2d(channels, channels, modes1, modes2)
        self.conv = Conv2d(channels, channels, kernel_size=1)
        # self.norm = nn.InstanceNorm2d(channels)
        
    def forward(self, x):
        # Spectral path
        x_spec = self.spectral_conv(x)
        # Spatial path
        x_conv = self.conv(x)
        # Combine and activate
        return F.tanh(x_spec + x_conv)


class PirateFNOBlock(nn.Module):
    def __init__(self, channels, modes1, modes2):
        super().__init__()
        
        self.f = FNOBlockN(channels, modes1, modes2)
        self.g = FNOBlockN(channels, modes1, modes2)
        self.h = FNOBlockN(channels, modes1, modes2)
        self.a = nn.Parameter(torch.tensor(0.0))
                
    def forward(self, x, u, v):
        f = self.f(x)
        z1 = torch.lerp(u,v,f)
        
        g = self.g(z1)
        z2 = torch.lerp(u,v,g)
        
        h = self.h(z2)
        y = torch.lerp(x,h,self.a)
        return h

class PirateFNO(nn.Module):
    def __init__(self, input_channels, output_channels,
                 hidden_channels=32, modes1=16, modes2=16, depth=4):
        super().__init__()
        self.in_channels = input_channels
        self.out_channels = output_channels
        
        # Input projection (all BCHW format)
        self.lift = Conv2d(input_channels, hidden_channels, kernel_size=7)
        
        self.U = FNOBlock(hidden_channels, modes1, modes2)
        self.V = FNOBlock(hidden_channels, modes1, modes2)

        # Fourier neural operator blocks
        self.pirate_blocks = nn.ModuleList([
            PirateFNOBlock(hidden_channels, modes1, modes2) 
            for _ in range(depth)
        ])
        
        # Output projection
        self.project = Conv2d(hidden_channels, output_channels, kernel_size=1)

        self.model = channel_vmap(self.fwd)
        
        
    def fwd(self, x):
        x = self.lift(x)
        u = self.U(x)
        v = self.V(x)
        
        for pirate in self.pirate_blocks:
            x = pirate(x,u,v)
                
        y = self.project(x)
        return y
        
        
    def forward(self,x):
        return self.model(x)



# Example usage
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Hyperparameters (adjust based on your problem)
    input_channels = 2     # Vorticity + forcing terms
    output_channels = 1    # Predicted vorticity
    hidden_channels = 64   # Increased capacity for 256x256
    modes = (16, 16)      # Fourier modes (height, width)
    depth = 6              # Number of FNO blocks
    
    model = FNO2D(
        input_channels=input_channels,
        output_channels=output_channels,
        hidden_channels=hidden_channels,
        modes1=modes[0],
        modes2=modes[1],
        depth=depth
    ).to(device)
    
    # Sample input: [Batch, Time, Channels, Height, Width]
    x = torch.randn(8, input_timesteps, input_channels, 256, 256, device=device)
    
    # Forward pass
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")