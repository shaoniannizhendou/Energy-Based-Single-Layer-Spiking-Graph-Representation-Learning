import os
from contextlib import contextmanager

import torch
from torch_geometric.datasets import Amazon, Coauthor, Planetoid

from utils import stratified_split


@contextmanager
def ogb_torch_load_compat():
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
    print(f"Preparing {dataset_name} at {data_path}")

    if dataset_name in ["Photo", "Computers", "CS", "Physics"]:
        if dataset_name in ["Photo", "Computers"]:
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

    elif dataset_name == "arXiv":
        try:
            from ogb.nodeproppred import PygNodePropPredDataset
            import torch_geometric.transforms as T
        except ImportError as exc:
            raise ImportError("Please install ogb for arXiv support.") from exc

        with ogb_torch_load_compat():
            dataset = PygNodePropPredDataset(name="ogbn-arxiv", root=data_path, transform=T.ToUndirected())

        data = dataset[0]
        data.y = data.y.squeeze()
        num_features = dataset.num_node_features
        num_classes = dataset.num_classes

        split_idx = dataset.get_idx_split()
        train_idx = split_idx["train"]
        val_idx = split_idx["valid"]
        test_idx = split_idx["test"]

        data.train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        data.val_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        data.test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        data.train_mask[train_idx] = True
        data.val_mask[val_idx] = True
        data.test_mask[test_idx] = True

    else:
        dataset = Planetoid(root=data_path, name=dataset_name, split="full")
        data = dataset[0]
        num_features = dataset.num_node_features
        num_classes = dataset.num_classes

    data.y = data.y.to(torch.long)
    print(
        f"nodes={data.num_nodes} features={num_features} classes={num_classes} "
        f"train={int(data.train_mask.sum())} val={int(data.val_mask.sum())} test={int(data.test_mask.sum())}"
    )
    return data, num_features, num_classes
