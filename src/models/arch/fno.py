import torch
import torch.nn as nn
import torch.nn.functional as F

from .util import *
from .blocks import Conv2d

class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1  # Fourier modes in height dimension
        self.modes2 = modes2  # Fourier modes in width dimension
        
        # Complex weights for Fourier domain operations
        self.weights = nn.Parameter(
            (1 / (in_channels * out_channels)) * 
            torch.rand(in_channels, out_channels, modes1, modes2, 2, 
                       dtype=torch.float32)
        )

    def complex_mul(self, input, weights):
        return torch.einsum("bixy,ioxy->boxy", input, 
                           torch.view_as_complex(weights))

    def forward(self, x):
        # Input shape: [B, in_channels, H, W]
        batchsize = x.shape[0]
        size_h, size_w = x.shape[-2], x.shape[-1]
        
        # Compute Fourier coefficients
        x_ft = torch.fft.rfft2(x, norm="ortho")
        # x_ft shape: [B, in_channels, H, W//2+1]
        
        # Output Fourier coefficients (half-sized in width dimension)
        out_ft = torch.zeros(batchsize, self.out_channels, 
                            size_h, size_w // 2 + 1, 
                            device=x.device, dtype=torch.complex64)
        
        # Multiply relevant Fourier modes
        out_ft[:, :, :self.modes1, :self.modes2] = self.complex_mul(
            x_ft[:, :, :self.modes1, :self.modes2], self.weights)
        
        # Inverse FFT to physical space
        x = torch.fft.irfft2(out_ft, s=(size_h, size_w), norm="ortho")
        return x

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

# https://arxiv.org/abs/2306.10619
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