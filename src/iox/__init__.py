from .load import load_data

from .viscous_burgers_1d_data import viscous_burgers_1d_data
from .delay_2d_data import delay_2d_data

datasets = {
    'viscous_burgers_1d_data': viscous_burgers_1d_data,
    'delay_2d_data': delay_2d_data
}
