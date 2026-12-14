from .load import load_data

from .viscous_burgers_1d_data import viscous_burgers_1d_data
from .delay_2d_data import delay_2d_data
from .decaying_qg_turbulence import decaying_qg_turbulence_data
from .easy_qg_turbulence import easy_qg_turbulence_data

datasets = {
    'viscous_burgers_1d_data': viscous_burgers_1d_data,
    'delay_2d_data': delay_2d_data,
    'decaying_qg_turbulence': decaying_qg_turbulence_data,    
    'easy_qg_turbulence': easy_qg_turbulence_data,
}
