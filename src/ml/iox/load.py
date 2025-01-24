import h5py
import torch
from torch.utils.data import DataLoader
import numpy as np
import os

import logging
logger = logging.getLogger('load')
# from utilities.gpu import device

class Normalize():
    def __init__(self, data):
    
        self.mean = torch.mean(data, dim=(0,2,3), keepdim=True) # N H W, C
        self.range = torch.amax(data, dim=(0,2,3), keepdim=True) \
            - torch.amin(data, dim=(0,2,3), keepdim=True)
            
        assert torch.all(self.range > 0), 'range must be positive'
    
    def __call__(self, x):
        return (x - self.mean) / (self.range)

def load_h5(filepath, **kwargs):
    with h5py.File(filepath, 'r') as file:
        data = torch.from_numpy(np.array(list(file['fields']))) #.to(device) # N C H W
    return data

def load_npy(filepath, **kwargs):
    data = torch.from_numpy(np.load(filepath)).to(torch.float32) #.to(device) # N C H W
    return data
    
def loaders(folder, **kwargs):
    logger.info(f'Loading data from {folder}')
    if os.path.exists(f'{folder}train.h5'):
        _train = load_h5(f'{folder}train.h5')
        _test = load_h5(f'{folder}test.h5')
        _infer = load_h5(f'{folder}infer.h5')
    elif os.path.exists(f'{folder}train.npy'):
        _train = load_npy(f'{folder}train.npy')
        _test = load_npy(f'{folder}test.npy')
        _infer = load_npy(f'{folder}infer.npy')
    else:
        raise FileNotFoundError('No data found')
    logger.info(f'Train: {_train.shape}, Test: {_test.shape}, Infer: {_infer.shape}')
    
    norm = Normalize(_train)
    logger.info(f'Mean: {norm.mean}, Range: {norm.range}')
    train = norm(_train)
    test = norm(_test)
    infer = norm(_infer)
    datasets = [train, test, infer]
    logger.info('normalization complete')
    
    _loaders = [DataLoader(data, **kwargs, shuffle=shuffle, pin_memory=True) for data, shuffle in zip(datasets, [True, False, False])]
    logger.info('dataloaders created')
    return _loaders, [d.shape for d in datasets], datasets
    
if __name__ == '__main__':
    data = load_h5('data/MassBay/infer.h5')