# simple n-layer CNN with channel-averaging skip connections and conditioning
# similar to an overcomplete autoencoder (as channels increase) but space does not
# assumes BTCHW format

import torch
import torch.nn as nn

from .act import act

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

class Expander(nn.Module):
    def __init__(self, in_channels, k=3, activation='leaky', factor=2):
        super(Expander, self).__init__()
        
        self.factor = factor
        out_channels = in_channels * factor
        
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=k, padding='same', padding_mode='circular')
        self.act = act[activation]()
        
        # intialize weights to be close to zero
        nn.init.normal_(self.conv.weight, 0.0, 0.01)
        nn.init.constant_(self.conv.bias, 0.0)

    def forward(self, x):
        y = self.act(self.conv(x))
        skip = x.repeat_interleave(self.factor, dim=1)
        return y + skip
    
class Compressor(nn.Module):
    def __init__(self, in_channels, k=3, activation='leaky', factor=2):
        super(Compressor, self).__init__()
        
        self.factor = factor
        out_channels = in_channels // factor
        
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=k, padding='same', padding_mode='circular')
        self.act = act[activation]()
        
        # intialize weights to be close to zero
        nn.init.normal_(self.conv.weight, 0.0, 0.01)
        nn.init.constant_(self.conv.bias, 0.0)
    
    def forward(self, x):
        y = self.act(self.conv(x))
        skip = x.view(x.shape[0], x.shape[1] // self.factor, self.factor, *x.shape[2:]).mean(dim=2)
        return y + skip

class PixelCNN(nn.Module):
    def __init__(self, in_channels, cond_channels, lift_channels, n_layers=3, k=3, activation='relu', factor=2):
        super(PixelCNN, self).__init__()
        
        self.in_channels = in_channels
        self.cond_channels = cond_channels
        self.lift_channels = lift_channels
        self.n_layers = n_layers
        
        self.in_chan = in_channels + cond_channels

        model = [
            nn.Conv2d(self.in_chan, lift_channels, kernel_size=5, bias=True, padding='same', padding_mode='circular'),  # lift channels
        ]
        
        in_chan = lift_channels
        for i in range(n_layers):
            model.append(Expander(in_chan, k=k, activation=activation, factor=factor))
            in_chan *= factor    
        
        model.append(Expander(in_chan, k=k, activation=activation, factor=1)) # activation w skip in latent space
        
        for i in range(n_layers):
            model.append(Compressor(in_chan, k=k, activation=activation, factor=factor))
            in_chan //= factor
        
        model.append(nn.Conv2d(lift_channels, in_channels, kernel_size=1, bias=False))
        self._model = nn.Sequential(*model)
        self.model = time_vmap(self._model)
        
    def forward(self, x, cond=None):
        if cond is not None:
            x = torch.cat([x, cond], dim=2) # concatenate along the channel dimension
        return self.model(x)
        
        
        
def stabilize(x, amplitude=10):
    return torch.clamp(x, -amplitude, amplitude)
    