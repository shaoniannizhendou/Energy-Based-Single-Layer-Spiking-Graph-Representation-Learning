import os
import random
import numpy as np
import torch

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # 针对多GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def stratified_split(y, train_ratio=0.1, val_ratio=0.1):

    train_idx, val_idx, test_idx = [], [], []
    num_classes = y.max().item() + 1
    
    for c in range(num_classes):
      
        idx = (y == c).nonzero(as_tuple=True)[0]
     
        idx = idx[torch.randperm(idx.size(0))]
        
 
        num_train = int(idx.size(0) * train_ratio)
        num_val = int(idx.size(0) * val_ratio)
        
        train_idx.append(idx[:num_train])
        val_idx.append(idx[num_train:num_train+num_val])
        test_idx.append(idx[num_train+num_val:])
        
    train_idx = torch.cat(train_idx)
    val_idx = torch.cat(val_idx)
    test_idx = torch.cat(test_idx)
    
    return train_idx, val_idx, test_idx