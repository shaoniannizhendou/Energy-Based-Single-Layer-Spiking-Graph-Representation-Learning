import os
from contextlib import contextmanager

import torch
from torch_geometric.datasets import Amazon, Planetoid, Coauthor
from utils import stratified_split


@contextmanager
def ogb_torch_load_compat():
    """
    PyTorch 2.6+ defaults torch.load(weights_only=True), but OGB's cached
    processed graph objects still rely on full object deserialization.
    Temporarily restore the legacy behavior only while constructing OGB
    datasets from the local trusted cache.
    """
    original_torch_load = torch.load

    def compat_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    torch.load = compat_torch_load
    try:
        yield
    finally:
        torch.load = original_torch_load

def get_dataset(dataset_name, data_path):

    os.makedirs(data_path, exist_ok=True)

    if dataset_name in ['Photo', 'Computers', 'CS', 'Physics']:
        if dataset_name in ['Photo', 'Computers']:
            dataset = Amazon(root=data_path, name=dataset_name)
        else:
            dataset = Coauthor(root=data_path, name=dataset_name)
        
        data = dataset[0]
        
        train_idx, val_idx, test_idx = stratified_split(data.y, train_ratio=0.1, val_ratio=0.1)
        
        data.train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        data.val_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        data.test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        
        data.train_mask[train_idx] = True
        data.val_mask[val_idx] = True
        data.test_mask[test_idx] = True
        
        num_features = dataset.num_node_features
        num_classes = dataset.num_classes

    elif dataset_name in ['arXiv', 'MAG']:
        try:
            from ogb.nodeproppred import PygNodePropPredDataset
            import torch_geometric.transforms as T
            from torch_geometric.utils import to_undirected
            from torch_geometric.data import Data
        except ImportError:
            raise ImportError("pip install ogb")
            
        ogb_dataset_name = 'ogbn-arxiv' if dataset_name == 'arXiv' else 'ogbn-mag'

        
        if dataset_name == 'arXiv':
            with ogb_torch_load_compat():
                dataset = PygNodePropPredDataset(name=ogb_dataset_name, root=data_path, transform=T.ToUndirected())
            data = dataset[0]
            data.y = data.y.squeeze() 
            
            num_features = dataset.num_node_features
            num_classes = dataset.num_classes
            
            split_idx = dataset.get_idx_split()
            train_idx, val_idx, test_idx = split_idx["train"], split_idx["valid"], split_idx["test"]
            
        elif dataset_name == 'MAG':
            with ogb_torch_load_compat():
                dataset_raw = PygNodePropPredDataset(name=ogb_dataset_name, root=data_path)
            data_hetero = dataset_raw[0]
            
            paper_x = data_hetero.x_dict['paper']
            paper_y = data_hetero.y_dict['paper'].squeeze()
            paper_edge_index = data_hetero.edge_index_dict[('paper', 'cites', 'paper')]
            paper_edge_index = to_undirected(paper_edge_index)
            
            data = Data(x=paper_x, edge_index=paper_edge_index, y=paper_y)
            data.num_nodes = paper_x.size(0)
            
            num_features = data.x.size(1)
            num_classes = 349  
            
            split_idx = dataset_raw.get_idx_split()
            train_idx, val_idx, test_idx = split_idx["train"]["paper"], split_idx["valid"]["paper"], split_idx["test"]["paper"]
            
        data.train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        data.val_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        data.test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        
        data.train_mask[train_idx] = True
        data.val_mask[val_idx] = True
        data.test_mask[test_idx] = True


    else:
        dataset = Planetoid(root=data_path, name=dataset_name, split='full')
        data = dataset[0]
        num_features = dataset.num_node_features
        num_classes = dataset.num_classes
        
    data.y = data.y.to(torch.long)
    
    return data, num_features, num_classes
