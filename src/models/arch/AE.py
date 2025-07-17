import torch
import torch.nn as nn
import torch.nn.functional as F

from .act import act as activation_functions
from .blocks import Conv2d
### Expects BCHW throughout!


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, groups=1, activation='leaky'):
        super(ResBlock, self).__init__()

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding='same', padding_mode='circular', groups=groups)
        self.act = activation_functions[activation]()


        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = None
            
        torch.nn.init.normal_(self.conv.weight.data, 0.0, 0.0000002)
        torch.nn.init.constant_(self.conv.bias.data, 0.0)


    def forward(self, x):
        z = self.act(self.conv(x))
        residual = self.shortcut(x) if self.shortcut is not None else x
        return z + residual



class Upsample(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, factor=2, activation=None):
        super(Upsample, self).__init__()

        self.conv = nn.Conv2d(in_channels, out_channels * factor**2, kernel_size=kernel_size, padding='same', padding_mode='circular')

        if activation is not None:
            self.act = activation_functions[activation]()
        else:
            self.act = None

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor = factor
        assert out_channels * factor**2 % in_channels == 0, f"out_channels * factor**2 ({out_channels * factor**2}) must be divisible by in_channels ({in_channels})"
        self.repeats = out_channels * factor**2 // in_channels
        
        torch.nn.init.normal_(self.conv.weight.data, 0.0, 0.0000002)
        torch.nn.init.constant_(self.conv.bias.data, 0.0)

    def forward(self, x):
        y = self.conv(x)
        if self.act is not None:
            y = self.act(y)
            
        z = y + x.repeat_interleave(self.repeats, dim=1) # conv w skip
        return F.pixel_shuffle(z, self.factor)
    
class Downsample(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, factor=2, activation=None):
        super(Downsample, self).__init__()
        
        self.conv = nn.Conv2d(in_channels, out_channels // factor**2, kernel_size=kernel_size, padding='same', padding_mode='circular')
        
        if activation is not None:
            self.act = activation_functions[activation]()
        else:
            self.act = None
            
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor = factor
        assert out_channels % factor**2 == 0
        assert in_channels * factor**2 % out_channels == 0
        self.group_size = int(in_channels * factor**2 // out_channels)
        
        torch.nn.init.normal_(self.conv.weight.data, 0.0, 0.0000002)
        torch.nn.init.constant_(self.conv.bias.data, 0.0)

    def forward(self, x):
        y = self.conv(x)
        if self.act is not None:
            y = self.act(y)
        y = F.pixel_unshuffle(y, self.factor)

        x = F.pixel_unshuffle(x, self.factor)
        x = x.view(x.shape[0], self.out_channels, self.group_size, *x.shape[2:])
        x = x.mean(dim=2)  # Average over the group dimension

        return y + x  # Add the downsampled skip connection



class AE(nn.Module):
    def __init__(self, input_dim=1, lifted_dim=32, inter_dim=1024, n_layer=3, res_per_layer=2, groups=1,
                 activation='leaky'):
        super(AE, self).__init__()
        
        self.lifted_dim = lifted_dim

        encoder = [
                Conv2d(input_dim, lifted_dim, kernel_size=7, activation=activation),
            ]

        dim_list = [lifted_dim]

        for i in range(n_layer):
            out_dim = min(lifted_dim * 2, inter_dim)
            encoder.extend([ResBlock(lifted_dim, lifted_dim, kernel_size=3, groups=groups, activation=activation) for _ in range(res_per_layer)])
            encoder.append(Downsample(lifted_dim, out_dim, kernel_size=3, activation=activation))
            lifted_dim = out_dim
            dim_list.append(lifted_dim)


        self.encoder = nn.Sequential(*encoder)


        # decoder
        rdim_list = dim_list[::-1]
        decoder = []
        for i in range(n_layer):
            decoder.extend([ResBlock(rdim_list[i], rdim_list[i], kernel_size=3, groups=groups, activation=activation) for _ in range(res_per_layer)])
            decoder.append(Upsample(rdim_list[i], rdim_list[i+1], kernel_size=3, activation=activation))
        
        lifted_dim = rdim_list[-1]

        decoder.append(Conv2d(lifted_dim, input_dim, kernel_size=7))
        self.decoder = nn.Sequential(*decoder)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)
    