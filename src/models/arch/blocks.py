import torch
import torch.nn as nn
import torch.nn.functional as F

from .act import act as activation_functions



class Normalize(nn.Module):
    def __init__(self, channels, scale=1.0, stride=1):
        super(Normalize, self).__init__()

        self.norm = nn.Conv2d(channels, channels, kernel_size=1, stride=stride, groups=channels, bias=True)
        self.norm.weight.data.fill_(scale)
        self.norm.bias.data.fill_(0.0)

    def forward(self, x):
        return self.norm(x)

class Conv2d(torch.nn.Module): # nn.Conv2d but block multiplication: each block size = out_channels / groups...
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        bias: bool = True,
        groups=1,
        device=None,
        dtype=None,
        skip: bool = True,  # Whether to add a skip connection
        activation = None
    ) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self._conv = torch.nn.Conv2d(in_channels=in_channels,
                                     out_channels=out_channels,
                                     kernel_size=kernel_size,
                                     groups=groups,
                                     bias=bias,
                                     device=device,
                                     dtype=dtype,
                                     padding='same',
                                     padding_mode='circular')
        
        if activation is not None:
            self.act = activation_functions[activation]()
        else:
            self.act = None
        
        if in_channels >= out_channels:
            assert in_channels % out_channels == 0, "in_channels must be divisible by out_channels for skip"
            self.group_size = int(in_channels // out_channels)
            self.downsample = True
        else:
            assert out_channels % in_channels == 0, "out_channels must be divisible by in_channels for skip"
            self.group_size = int(out_channels // in_channels)
            self.downsample = False

        self.skip = skip
        # initialize convolution to 0 
        torch.nn.init.normal_(self._conv.weight.data, 0.0, 0.0000002)
        torch.nn.init.constant_(self._conv.bias.data, 0.0) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self._conv(x)
        
        if self.act is not None:
            z = self.act(z)
        
        if self.skip:
            if self.downsample:
                z = z + x.view(x.shape[0], self.out_channels, self.group_size, *x.shape[2:]).mean(dim=2)  # Average over the group dimension
            else:
                z = z + x.repeat_interleave(self.group_size, dim=1)  # Repeat each channel group_size times

        return z



# class ResBlock(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1, activation='leaky_relu'):
#         super(ResBlock, self).__init__()
#         self.process = nn.Sequential(
#             nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, groups=groups),
#             activation_functions[activation](),
#             Normalize(out_channels, scale=0.0, stride=stride)
#         )

#         if in_channels != out_channels or stride != 1:
#             self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
#         else:
#             self.shortcut = None

#     def forward(self, x):
#         z = self.process(x)
#         residual = self.shortcut(x) if self.shortcut is not None else x
#         return z + residual
    
class PositionalEncoding(nn.Module):
    def __init__(self, channels, img_size):
        super(PositionalEncoding, self).__init__()
        self.img_size = img_size
        self.channels = channels

        # Create positional encoding matrix
        self.scale = nn.Parameter(torch.rand(1, channels, 1, 1) * 0.01, requires_grad=False)  # Scale factor for positional encoding
        self.register_buffer('positional_encoding', self._generate_positional_encoding())

        print(f"PositionalEncoding initialized with shape: {self.positional_encoding.shape} and scale: {self.scale.shape}")


    def _generate_positional_encoding(self):
        """
        Generate 2D positional encoding with Fourier features (PIP-style)
        Returns a tensor of shape (1, latent_dim, latent_img_size, latent_img_size)
        """
        d_model = self.channels
        height = width = self.img_size
        
        # Normalize coordinates to [0, 1] range
        y_pos = torch.arange(height, dtype=torch.float32)
        x_pos = torch.arange(width, dtype=torch.float32)
        y_pos_normalized = y_pos / height  # Avoid division by zero
        x_pos_normalized = x_pos / width

        fmax = height / 2

        # Prepare frequency parameters
        m = d_model // 4  # Each coordinate uses 2 features per frequency (sin/cos)
        freqs = [fmax ** (i / (m - 1)) for i in range(m)]
        freqs = torch.tensor(freqs, dtype=torch.float32)
        
        # Broadcast operations for efficiency
        y_grid = y_pos_normalized.view(-1, 1, 1)    # [H, 1, 1]
        x_grid = x_pos_normalized.view(1, -1, 1)     # [1, W, 1]
        freqs = freqs.view(1, 1, -1)                 # [1, 1, m]

        # Compute arguments for trigonometric functions
        arg_y = 2 * math.pi * y_grid * freqs         # [H, 1, m]
        arg_x = 2 * math.pi * x_grid * freqs         # [1, W, m]

        # Compute Fourier features for Y and X coordinates
        features_y = torch.cat([
            torch.sin(arg_y),
            torch.cos(arg_y)
        ], dim=-1)                                   # [H, 1, 2*m]
        
        features_x = torch.cat([
            torch.sin(arg_x),
            torch.cos(arg_x)
        ], dim=-1)                                   # [1, W, 2*m]

        # Combine features (broadcast to full grid)
        features_y = features_y.expand(-1, width, -1)  # [H, W, 2*m]
        features_x = features_x.expand(height, -1, -1) # [H, W, 2*m]
        pe = torch.cat([features_y, features_x], dim=-1)  # [H, W, 4*m]

        # Format as (1, C, H, W)
        return pe.permute(2, 0, 1).unsqueeze(0)

    def forward(self, x):
        return x  #+ self.positional_encoding * self.scale

# class Upsample(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, factor=2):
#         super(Upsample, self).__init__()

#         self.conv = nn.Conv2d(in_channels, out_channels * factor**2, kernel_size=kernel_size, stride=stride, padding=padding)

#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.factor = factor
#         assert out_channels * factor**2 % in_channels == 0, f"out_channels * factor**2 ({out_channels * factor**2}) must be divisible by in_channels ({in_channels})"
#         self.repeats = out_channels * factor**2 // in_channels

#     def forward(self, x):
#         z = self.conv(x) + x.repeat_interleave(self.repeats, dim=1) # conv w skip
#         return F.pixel_shuffle(z, self.factor)
    
# class Downsample(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, factor=2):
#         super(Downsample, self).__init__()
        
#         self.conv = nn.Conv2d(in_channels, out_channels // factor**2, kernel_size=kernel_size, stride=stride, padding=padding)

#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.factor = factor
#         assert out_channels % factor**2 == 0
#         assert in_channels * factor**2 % out_channels == 0
#         self.group_size = int(in_channels * factor**2 // out_channels)

#     def forward(self, x):
#         y = self.conv(x)
#         y = F.pixel_unshuffle(y, self.factor)

#         x = F.pixel_unshuffle(x, self.factor)
#         x = x.view(x.shape[0], self.out_channels, self.group_size, *x.shape[2:])
#         x = x.mean(dim=2)  # Average over the group dimension

#         return y + x  # Add the downsampled skip connection
