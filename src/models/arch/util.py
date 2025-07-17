import torch
import torch.nn as nn
    
def time_vmap(function):
    def wrapper(x, *args, **kwargs):
        B, T, C, H, W = x.shape
        x = x.view(B*T, C, H, W)
        x = function(x, *args, **kwargs)
        return x.view(B, T, *x.shape[1:])
    return wrapper

def channel_vmap(function):
    def wrapper(x, *args, **kwargs):
        B, T, C, H, W = x.shape
        x = x.view(B, T*C, H, W)
        x = function(x, *args, **kwargs)
        _, TC, _, _ = x.shape
        return x.view(B, TC // C, C, H, W)
    return wrapper

class SpectralInstanceNorm2d(nn.Module):
    def __init__(self, chan, track_running_stats=True, **kwargs):
        super(SpectralInstanceNorm2d, self).__init__()
        self.real = nn.InstanceNorm2d(chan, track_running_stats = track_running_stats, **kwargs)
        self.imag = nn.InstanceNorm2d(chan, track_running_stats = track_running_stats, **kwargs)
    
    def forward(self, x):
        return torch.complex(self.real(x.real), self.imag(x.imag))
