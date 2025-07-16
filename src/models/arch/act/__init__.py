from .sine import Sine, AddSine
import torch.nn as nn

act={
    'sine': Sine,
    'add_sine': AddSine,
    'relu': nn.ReLU,
    'leaky': nn.LeakyReLU,
    'gelu': lambda *args: nn.GELU(approximate='tanh'),
    'none': nn.Identity,
}