import torch
import torch.nn as nn
import torch.nn.functional as F

from .act import act as activation_functions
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

class SpectralActivation(torch.nn.Module):
    def __init__(self, activation):
        super().__init__()
        self.act = activation_functions[activation]()

    def forward(self, x):
        return torch.polar(self.act(torch.abs(x)), x.angle())

class NLSpectralConv2d(nn.Module):
    def __init__(self, in_channels, modes1, modes2, activation):
        super().__init__()
        self.in_channels = in_channels
        self.modes1 = modes1  # Fourier modes in height dimension
        self.modes2 = modes2  # Fourier modes in width dimension
        
        self.pointwise = nn.Sequential(
                # SpectralInstanceNorm2d(in_channels),
                Conv2d(in_channels, in_channels, kernel_size=1, dtype=torch.cfloat, skip=False),
                SpectralActivation(activation),
                Conv2d(in_channels, in_channels, kernel_size=1, dtype=torch.cfloat, skip=False),
            )

        self.magnitude = nn.Parameter(
            torch.randn((in_channels, modes1, modes2), dtype=torch.float32) * 0.0001
        )
        self.phase = nn.Parameter(
            torch.randn((in_channels, modes1, modes2), dtype=torch.float32) * 0.0001
        )

    def forward(self, x):
        # Input shape: [B, in_channels, H, W]
        batchsize = x.shape[0]
        size_h, size_w_orig, size_w = x.shape[-2], x.shape[-1], x.shape[-1]//2 + 1
        
        # print(x.shape)
        
        conv = torch.ones(batchsize, self.in_channels, size_h, size_w, dtype=torch.cfloat, device=self.magnitude.device)
        
        # Compute Fourier coefficients # x_ft shape: [B, in_channels, H, W//2+1]
        x_ft = torch.fft.rfft2(x, norm="ortho")
        
        adj = self.pointwise(x_ft[:,:,:self.modes1,:self.modes2])        
        mag = torch.sigmoid(self.magnitude[None,...] + torch.abs(adj))
        phase = self.phase[None,...] + torch.angle(adj)
        
        conv[:,:,:self.modes1,:self.modes2] = torch.polar(mag, phase)
        out_ft = x_ft * conv
        
        # Inverse FFT to physical space
        x = torch.fft.irfft2(out_ft, s=(size_h, size_w_orig), norm="ortho")
        return x
    
    
    
class NLSpectralConvReduced2d(nn.Module):
    def __init__(self, in_channels, modes1, modes2, activation):
        super().__init__()
        self.in_channels = in_channels
        self.modes1 = modes1  # Fourier modes in height dimension
        self.modes2 = modes2  # Fourier modes in width dimension

        self.magnitude = nn.Parameter(
            torch.randn((in_channels, modes1, modes2), dtype=torch.float32) * 0.0001
        )
        self.phase = nn.Parameter(
            torch.randn((in_channels, modes1, modes2), dtype=torch.float32) * 0.0001
        )

    def forward(self, x):
        # Input shape: [B, in_channels, H, W]
        batchsize = x.shape[0]
        size_h, size_w_orig, size_w = x.shape[-2], x.shape[-1], x.shape[-1]//2 + 1
        
        # print(x.shape)
        
        conv = torch.ones(batchsize, self.in_channels, size_h, size_w, dtype=torch.cfloat, device=self.magnitude.device)
        
        # Compute Fourier coefficients # x_ft shape: [B, in_channels, H, W//2+1]
        x_ft = torch.fft.rfft2(x, norm="ortho")
            
        mag = torch.sigmoid(self.magnitude[None,...])
        phase = self.phase[None,...]
        
        conv[:,:,:self.modes1,:self.modes2] = torch.polar(mag, phase)
        out_ft = x_ft * conv
        
        # Inverse FFT to physical space
        x = torch.fft.irfft2(out_ft, s=(size_h, size_w_orig), norm="ortho")
        return x