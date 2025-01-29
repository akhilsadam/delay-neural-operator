import h5py
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os

# default parameters
default_memory_length = 20
default_predict_length = 20

import logging
logger = logging.getLogger('load')
# from utilities.gpu import device

class TimeSeriesDataset(Dataset):
    def __init__(self, data, memory_length, predict_length):
        self.data = data
        self.memory_length = memory_length
        self.predict_length = predict_length

    def __len__(self):
        return len(self.data) - self.memory_length

    def __getitem__(self, idx):
        x = self.data[idx:idx + self.memory_length]
        y = self.data[idx + self.memory_length: idx + self.memory_length + self.predict_length]
        return x, y

class Normalize():
    def __init__(self, data, **kwargs):
        
        self.kwargs = kwargs
        
        _n = len(data.shape)
        pos_args = tuple(range(2, _n))
    
        self.mean = torch.mean(data, dim=(0,*pos_args), keepdim=True) # N H W, C
        self.range = torch.amax(data, dim=(0,*pos_args), keepdim=True) \
            - torch.amin(data, dim=(0,*pos_args), keepdim=True)
            
        assert torch.all(self.range > 0), 'range must be positive'
    
    def __call__(self, x, mode):
        
        memory_length = self.kwargs.get(f'{mode}_memory_length', default_memory_length)
        predict_length = self.kwargs.get(f'{mode}_predict_length', default_predict_length)
        
        return TimeSeriesDataset((x - self.mean) / (self.range), memory_length, predict_length)
    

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
    
    norm = Normalize(_train, **kwargs)
    logger.info(f'Mean: {norm.mean}, Range: {norm.range}')
    train = norm(_train, 'train')
    test = norm(_test, 'test')
    infer = norm(_infer, 'test')
    datasets = [train, test, infer]
    logger.info('normalization complete')
    
    _loaders = [DataLoader(data, **kwargs, shuffle=shuffle, pin_memory=True) for data, shuffle in zip(datasets, [True, False, False])]
    logger.info('dataloaders created')
    return _loaders, [d.shape for d in datasets], datasets
    
if __name__ == '__main__':
    data = load_h5('data/VB/infer.npy')