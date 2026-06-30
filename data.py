import torch
from torch.utils.data import RandomSampler, TensorDataset, Subset
from torch.utils.data import DataLoader as TorchDataLoader

from ogb.graphproppred import PygGraphPropPredDataset
from ogb.nodeproppred import PygNodePropPredDataset

import graphbench

from typing import Tuple, Union
from torch import Tensor

import torch_geometric as pyg
from torch_geometric.data import Data, Dataset
from torch_geometric.utils import subgraph
from torch_geometric import transforms as T
from torch_geometric.loader import DataLoader, GraphSAINTNodeSampler  # PyG DataLoader!
from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage
from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage

from omegaconf import OmegaConf
import lightning as pl

# New torch.load functionality support
torch.serialization.add_safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage])
import os

from embed_text import load_or_embed_prompts
from utils import get_device

from typing import Union, List, Tuple, Iterator, Optional
from collections.abc import Iterable
from collections import namedtuple


TUDATASETS = ["MUTAG", "PROTEINS", "NCI1", "NCI109", "ENZYMES", "REDDIT-BINARY", "REDDIT-MULTI-5K", "REDDIT-MULTI-12K", "COLLAB", "IMDB-BINARY", "IMDB-MULTI"]
GRAPHBENCH_DATASETS = ["electronic_circuits_5_eff", "electronic_circuits_5_vout", "electronic_circuits_7_eff", "electronic_circuits_7_vout", "electronic_circuits_10_eff", "electronic_circuits_10_vout", "bluesky_replies", "bluesky_quotes"]


def collate_prompts(batch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Collate function for prompts with variable length sequences.
    
    Takes a batch of tensors with shape [L, features] where L varies across samples,
    pads them to the same length, and creates a mask indicating valid tokens.
    
    Args:
        batch: List of tensors, each with shape [L_i, features] where L_i varies
        
    Returns:
        tuple: (padded_batch, mask)
            - padded_batch: Tensor of shape [batch_size, max_L, features]
            - mask: Boolean tensor of shape [batch_size, max_L] where True indicates valid tokens
    """
    if not batch:
        return torch.empty(0), torch.empty(0, dtype=torch.bool)

    # Get dimensions
    batch_size = len(batch)

    if isinstance(batch[0], tuple):
        batch = torch.stack([item[0] for item in batch], dim=0)

    # Handle sentence embeddings: 1D tensors [features]
    if batch[0].dim() == 1:
        stacked = torch.stack(batch, dim=0)           # [batch_size, features]
        padded_batch = stacked.unsqueeze(1)            # [batch_size, 1, features]
        mask = torch.ones(batch_size, 1, dtype=torch.bool)
        return padded_batch, mask

    # Token-level embeddings: 2D tensors [L, features] with variable L
    feature_dim = batch[0].shape[-1]
    lengths = [tensor.shape[0] for tensor in batch]
    max_length = max(lengths)

    # Create padded tensor and mask
    padded_batch = torch.zeros(batch_size, max_length, feature_dim, dtype=batch[0].dtype)
    mask = torch.zeros(batch_size, max_length, dtype=torch.bool)

    # Fill in the data and mask
    for i, tensor in enumerate(batch):
        length = lengths[i]
        padded_batch[i, :length] = tensor
        mask[i, :length] = True

    return padded_batch, mask


class MultiDataLoader(Iterable):
    """
    A dataloader that combines multiple dataloaders and returns tuples of batches.
    
    This class accepts multiple dataloaders upon initialization and validates that all
    dataloaders have the same number of batches. In each iteration, it returns a tuple
    containing one batch from each dataloader.
    
    This follows PyTorch's DataLoader interface patterns while combining multiple sources.
    
    Args:
        *dataloaders: Variable number of dataloaders to combine
        
    Raises:
        ValueError: If dataloaders don't have the same number of batches or no dataloaders provided
    """
    
    def __init__(self, *dataloaders):
        if len(dataloaders) == 0:
            raise ValueError("At least one dataloader must be provided")
            
        # Validate that all inputs are iterable and have length
        for i, dl in enumerate(dataloaders):
            if not hasattr(dl, '__iter__'):
                raise TypeError(f"Dataloader {i} is not iterable")
            if not hasattr(dl, '__len__'):
                raise TypeError(f"Dataloader {i} does not have __len__ method")
                
        self.dataloaders = dataloaders
        
        # Validate that all dataloaders have the same number of batches
        batch_counts = [len(dl) for dl in dataloaders]
        if not all(count == batch_counts[0] for count in batch_counts):
            raise ValueError(
                f"All dataloaders must have the same number of batches. "
                f"Got batch counts: {batch_counts}"
            )
            
        self.num_batches = batch_counts[0]
        
        # Store properties similar to PyTorch DataLoader
        self.batch_size = dataloaders[0].batch_size
        self.dataset = tuple(dl.dataset for dl in dataloaders)
    
    def __len__(self) -> int:
        """Return the number of batches (same for all dataloaders)."""
        return self.num_batches
    
    def __iter__(self) -> Iterator[Tuple]:
        """
        Iterate through all dataloaders simultaneously, yielding tuples of batches.
        
        Yields:
            tuple: A tuple containing one batch from each dataloader
            
        Raises:
            RuntimeError: If any dataloader is exhausted unexpectedly
        """
        iterators = [iter(dl) for dl in self.dataloaders]
        
        for _ in range(self.num_batches):
            batches = []
            for iterator in iterators:
                batch = next(iterator)
                batches.append(batch)
            
            yield tuple(batches)
    
    def __repr__(self) -> str:
        """String representation of the MultiDataLoader."""
        return (f"MultiDataLoader(num_dataloaders={len(self.dataloaders)}, "
                f"num_batches={self.num_batches}, "
                f"batch_size={self.batch_size})")

def add_virtual_node(data):
    num_nodes = data.num_nodes
    # Add virtual node features (zero vector of same dim as node features)
    if data.x is not None:
        if data.x.dim() > 1:  # handle multi-dimensional node features
            virtual_node_feat = torch.zeros(
                (1, *data.x.size()[1:]), dtype=data.x.dtype, device=data.x.device
            )
        else:  # handle 1D node features
            virtual_node_feat = torch.zeros(
                (1,), dtype=data.x.dtype, device=data.x.device
            )
        data.x = torch.cat([data.x, virtual_node_feat], dim=0)
    else:
        data.x = None

    virtual_node_idx = num_nodes

    # Only add incoming edges: from all nodes to the virtual node
    row = torch.arange(num_nodes)
    col = torch.full((num_nodes,), virtual_node_idx, dtype=torch.long)
    virtual_edges = torch.stack([row, col], dim=0)
    data.edge_index = torch.cat([data.edge_index, virtual_edges], dim=1)

    # If edge_attr exists, add zeros for new edges
    if data.edge_attr is not None:
        edge_dim = data.edge_attr.size(-1) if data.edge_attr.dim() > 1 else 1  # handle 1D edge_attr
        virtual_edge_attr = torch.zeros(
            (num_nodes, edge_dim), dtype=data.edge_attr.dtype
        ).squeeze()  # squeeze in case of 1D
        data.edge_attr = torch.cat([data.edge_attr, virtual_edge_attr], dim=0)


    data.num_nodes = num_nodes + 1  # update node count
    return data


class NotHorribleAddSelfLoop(T.BaseTransform):
    """
    Add self-loop edges to a PyG Data object, handling existing edge attributes or edge weights. If there are edge attributes or weights, the new self-loops will receive a fill value of 1.0 with the same dtype and shape as the existing attributes/weights.

    This transform appends self-loop edges to data.edge_index. When the input Data contains
    edge attributes or edge weights, the transform will ensure newly added self-loops receive
    an appropriate fill value; otherwise, self-loops are added without any associated edge
    attribute/weight.

    Parameters:
    - data (torch_geometric.data.Data): input graph data to be transformed.

    Returns:
    - torch_geometric.data.Data: the input Data with self-loop edges added to data.edge_index.
      If applicable, corresponding attributes/weights for added edges are created as described above.

    Notes:
    - Added self-loop edges occur even when attr is None (i.e., the transform will still add edges
      but will not create corresponding edge attributes/weights in that case).
    """

    def forward(self, data):
        if data.edge_index is None:
            attr = None
            fill_value = None
        elif data.edge_attr is not None:
            attr = "edge_attr"
            fill_value = torch.zeros_like(data.edge_attr[0])
        elif data.edge_weight is not None:
            attr = "edge_weight"
            fill_value = torch.ones_like(data.edge_weight[0])
        else:
            attr = None
            fill_value = None
        return T.AddSelfLoops(attr=attr, fill_value=fill_value)(data)


class AddVirtualNode(T.BaseTransform):

    def forward(self, data):
        return add_virtual_node(data)


class ToFloat(T.BaseTransform):
    """
    Transform that ensures node features (`x`) and edge attributes (`edge_attr`)
    are converted to torch.float tensors.

    This handles cases where attributes may be numpy arrays or Python lists by
    converting them to tensors first.
    """

    def forward(self, data):
        # Convert node features to float
        if hasattr(data, 'x') and data.x is not None:
            if not isinstance(data.x, torch.Tensor):
                data.x = torch.as_tensor(data.x)
            data.x = data.x.float()

        # Convert edge attributes to float (if present)
        if hasattr(data, 'edge_attr') and data.edge_attr is not None:
            if not isinstance(data.edge_attr, torch.Tensor):
                data.edge_attr = torch.as_tensor(data.edge_attr)
            data.edge_attr = data.edge_attr.float()

        return data


class OneHotToToken(T.BaseTransform):
    """Convert one-hot node features and/or edge attributes into token IDs.

    This transform will overwrite `data.x` and/or `data.edge_attr` in-place with
    1D `torch.long` tensors of token indices when those attributes are detected
    to be one-hot encoded. If `data.edge_attr` is already a 1D integer tensor,
    it will be converted to `torch.long`.

    Args:
        eps: Tolerance used when detecting values close to 0 or 1.
    """

    def __init__(self, eps: float = 1e-4):
        self.eps = eps

    def _is_one_hot(self, tensor: torch.Tensor) -> bool:
        # Only 2D tensors can be one-hot matrices
        if tensor is None or tensor.dim() != 2:
            return False

        # Each row should sum approximately to 1
        sums = tensor.sum(dim=1)
        if not torch.allclose(sums, torch.ones_like(sums), atol=self.eps, rtol=0):
            return False

        # Values should be close to 0 or 1
        near_zero = tensor.abs() <= self.eps
        near_one = (tensor - 1.0).abs() <= self.eps
        if not torch.logical_or(near_zero, near_one).all():
            return False

        return True

    def forward(self, data: Data) -> Data:
        # Node features
        if hasattr(data, 'x') and data.x is not None:
            try:
                x = data.x
                if self._is_one_hot(x):
                    data.x = x.argmax(dim=1).long()
            except Exception:
                # Leave data.x unchanged on unexpected errors
                pass

        # Edge attributes
        if hasattr(data, 'edge_attr') and data.edge_attr is not None:
            try:
                e = data.edge_attr
                if e.dim() == 1 and e.dtype in (torch.int64, torch.int32, torch.long):
                    data.edge_attr = e.long()
                elif self._is_one_hot(e):
                    data.edge_attr = e.argmax(dim=1).long()
            except Exception:
                pass

        return data


class RandomNodeFeatures(T.BaseTransform):
    """Randomly initialize node features for each graph in the dataset.

    This transform will overwrite `data.x` in-place with a 2D tensor of random values
    drawn from a normal distribution. The shape of the tensor will be (num_nodes, num_features).

    Args:
        num_features (int): The number of features for each node.
    """

    def __init__(self, num_features: int = 1):
        self.num_features = num_features

    def forward(self, data: Data) -> Data:
        data.x = torch.randn((data.num_nodes, self.num_features), dtype=torch.float)
        return data


def load_graphbench(dataset_name: str, gb_root: str, add_virtual_node: bool, add_self_loop: Optional[bool] = True, constant_node_features: Optional[bool] = False, random_node_features: Optional[bool] = False, *args, **kwargs) -> dict[str, Dataset]:
    """
    Load a GraphBench dataset with optional virtual node addition.
    
    Args:
        dataset_name (str): Name of the GraphBench dataset
        gb_root (str): Root directory path for storing GraphBench datasets
        add_virtual_node (bool): If True, adds a virtual node to all graphs in the dataset. The virtual node will be connected to all other nodes in the graph with a directional incoming edge. Don't use for node-classification datasets.
        add_self_loop (bool, optional): If True, adds self-loops to all nodes in all graphs in the dataset.

    Returns:
        Dict[str, Dataset]: The loaded GraphBench dataset splits with optional virtual node transformation
    """

    transforms = []

    # Add self-loop to each graph in the dataset, if specified
    if add_self_loop:
        transforms.append(NotHorribleAddSelfLoop())

    # Add virtual node to each graph in the dataset, if specified
    if add_virtual_node:
        transforms.append(AddVirtualNode())

    # Set node features as a constant value of 1.0
    if constant_node_features:
        transforms.append(T.Constant(value=1.0))
    elif random_node_features:
        transforms.append(RandomNodeFeatures(num_features=1))

    if transforms:
        transform = T.Compose(transforms)
    else:
        transform = None

    # The amateur level loader that wasn't tested by its developers a single 
    # time doesn't handle pre_transform properly. If called without needed 
    # modifications to the GraphBench library, it will raise an exception. 
    loader = graphbench.Loader(
        root=gb_root,
        dataset_names=[dataset_name],
        pre_transform=transform,
    )
    
    # This implementation assumes only one dataset is loaded at a time; 
    # GraphBench returns a list of dictionaries.
    # If a dataset represents multiple sub-datasets 
    # (such as socialnetworks or electronic_circuits), only the first one is 
    # returned.
    ds = loader.load()[0]
    
    train_ds, val_ds, test_ds = ds['train'], ds['valid'], ds['test']
    
    # Node level datasets
    if dataset_name.startswith("bluesky_"):
        train_ds = train_ds[0]
        val_ds = val_ds[0]
        test_ds = test_ds[0]
    
    # mimic OGB dataset interface
    dataset = namedtuple('Dataset', ['train', 'valid', 'test', 'name', 'num_tasks', 'num_classes', 'num_features', 'get_idx_split', 'num_edge_features'])
    dataset = dataset(
        train=train_ds,
        valid=val_ds,
        test=test_ds,
        name=dataset_name,
        num_tasks=train_ds.y.size(-1) if train_ds.y.dim() > 1 else 1,
        num_classes=1,
        num_features=train_ds.num_features,
        num_edge_features=train_ds.num_edge_features if hasattr(train_ds, 'num_edge_features') else 0,
        get_idx_split=lambda: {
            "train": 0,
            "valid": 1,
            "test": 2,
        }
    )

    return dataset


def load_ogb(dataset_name: str, ogb_root: str, add_virtual_node: bool, add_self_loop: Optional[bool] = True, constant_node_features: Optional[bool] = False, random_node_features: Optional[bool] = False, *args, **kwargs) -> Dataset:
    """
    Load an OGB dataset with optional virtual node addition.
    
    Args:
        dataset_name (str): Name of the OGB dataset (e.g., 'ogbg-molhiv', 'ogbn-arxiv')
        ogb_root (str): Root directory path for storing OGB datasets
        add_virtual_node (bool): If True, adds a virtual node to all graphs in the dataset. The virtual node will be connected to all other nodes in the graph with a directional incoming edge. Don't use for node-classification datasets.
        add_self_loop (bool, optional): If True, adds self-loops to all nodes in all graphs in the dataset.

    Returns:
        Dataset: The loaded OGB dataset with optional virtual node transformation
    """
    
    # resolve dataset type (node, graph)
    indicator = dataset_name.split("-")[0][-1]
    if indicator == "g":
        dataset_class = PygGraphPropPredDataset
        graph_level = True
    elif indicator == "n":
        dataset_class = PygNodePropPredDataset
        graph_level = False
    else:
        raise NotImplementedError(f"Missing support for OGB datasets like {dataset_name}")
    
    # Prevent both constant and random node features at the same time
    assert not (constant_node_features and random_node_features), "Cannot use both constant and random node features"

    transforms = []

    # Add self-loop to each graph in the dataset, if specified
    if add_self_loop:
        transforms.append(NotHorribleAddSelfLoop())

    # Add virtual node to each graph in the dataset, if specified
    if add_virtual_node:
        transforms.append(AddVirtualNode())

    # Set node features as a constant value of 1.0
    if constant_node_features:
        transforms.append(T.Constant(value=1.0))
    elif random_node_features:
        transforms.append(RandomNodeFeatures(num_features=1))

    if transforms:
        transform = T.Compose(transforms)
    else:
        transform = None

    dataset = dataset_class(
        name=dataset_name,
        root=ogb_root,
        pre_transform=transform
    )
    
    # add transductive split for node-level datasets
    if not graph_level:
        split = dataset.get_idx_split()
        train_indices = split["train"]
        val_indices = split["valid"]
        test_indices = split["test"]
        
        train_mask = torch.zeros(dataset.num_nodes, dtype=torch.bool)
        train_mask[train_indices] = True
        val_mask = torch.zeros(dataset.num_nodes, dtype=torch.bool)
        val_mask[val_indices] = True
        test_mask = torch.zeros(dataset.num_nodes, dtype=torch.bool)
        test_mask[test_indices] = True
        
        data = dataset[0]
        new_data = Data(x=data.x,
                        edge_index=data.edge_index,
                        edge_attr=data.edge_attr,
                        y=data.y,
                        train_mask=train_mask,
                        val_mask=val_mask,
                        test_mask=test_mask)
        dataset._data = new_data
    
    print(f"Loaded {dataset_name} dataset")
    
    return dataset


def load_pyg(dataset_name: str, pyg_root: str, add_virtual_node: bool, add_self_loop: Optional[bool] = True, constant_node_features: Optional[bool] = False, random_node_features: Optional[bool] = False, force_reload: Optional[bool] = False, *args, **kwargs) -> Dataset:
    """
    Load a PyG dataset with optional virtual node addition.
    
    Args:
        dataset_name (str): Name of the PyG dataset (e.g., 'MUTAG', 'Cora')
        pyg_root (str): Root directory path for storing PyG datasets
        add_virtual_node (bool): If True, adds a virtual node to all graphs in the dataset. The virtual node will be connected to all other nodes in the graph with a directional incoming edge. Don't use for node-classification datasets.
        add_self_loop (bool, optional): If True, adds self-loops to all nodes in all graphs in the dataset.

    Returns:
        Dataset: The loaded PyG dataset with optional virtual node transformation
    """
    
    assert not (constant_node_features and random_node_features), "Cannot use both constant and random node features"

    transforms = []

    # Add self-loop to each graph in the dataset, if specified
    if add_self_loop:
        transforms.append(NotHorribleAddSelfLoop())

    # Add virtual node to each graph in the dataset, if specified
    if add_virtual_node:
        transforms.append(AddVirtualNode())

    # Set node features as a constant value of 1.0
    if constant_node_features:
        transforms.append(T.Constant(value=1.0))
    elif random_node_features:
        transforms.append(RandomNodeFeatures(num_features=1))

    if transforms:
        transform = T.Compose(transforms)
    else:
        transform = None

    if dataset_name.lower() == "qm9":
        dataset = pyg.datasets.QM9(
            root=pyg_root,
            pre_transform=transform
        )
        dataset.name = "QM9"
        dataset.num_tasks = 1  # regression, 19 targets are specified by num_classes

        total_size = len(dataset)
        train_size = int(0.8 * total_size)
        val_size = int(0.1 * total_size)

        # Create random 8-1-1 split
        indices = torch.randperm(total_size)
        train_indices = indices[:train_size]
        val_indices = indices[train_size : train_size + val_size]
        test_indices = indices[train_size + val_size :]

        dataset.__idx_split = {
            "train": train_indices,
            "valid": val_indices,
            "test": test_indices
        }
        dataset.get_idx_split = lambda: dataset.__idx_split

    elif dataset_name.lower() == "zinc":
        train_ds = pyg.datasets.ZINC(
            root=pyg_root,
            split="train",
            pre_transform=transform,
        )
        val_ds = pyg.datasets.ZINC(
            root=pyg_root,
            split="val",
            pre_transform=transform,
        )
        test_ds = pyg.datasets.ZINC(
            root=pyg_root,
            split="test",
            pre_transform=transform,
        )

        # mimic OGB dataset interface
        dataset = namedtuple('Dataset', ['train', 'valid', 'test', 'name', 'num_tasks', 'num_classes', 'num_features', 'get_idx_split', 'num_edge_features'])
        dataset = dataset(
            train=train_ds,
            valid=val_ds,
            test=test_ds,
            name="ZINC",
            num_tasks=1,
            num_classes=1,
            num_features=train_ds.num_features,
            num_edge_features=4,  # ZINC has 4 edge types by default
            get_idx_split=lambda: {
                "train": 0,
                "valid": 1,
                "test": 2,
            }
        )

    elif dataset_name.lower() == "pubmed":
        dataset = pyg.datasets.Planetoid(
            root=pyg_root,
            name="PubMed",
            split="public",
            pre_transform=transform,
        )
        dataset.name = "PubMed"
        dataset.num_tasks = 1
        
        # Use the public split from the dataset
        data = dataset[0]
        train_mask = data.train_mask
        val_mask = data.val_mask
        test_mask = data.test_mask
        
        dataset.__idx_split = {
            "train": torch.where(train_mask)[0],
            "valid": torch.where(val_mask)[0],
            "test": torch.where(test_mask)[0],
        }
        dataset.get_idx_split = lambda: dataset.__idx_split

    elif dataset_name.lower() in ["cocs", "cophysics"]:
        name_map = {"cocs": "CS", "cophysics": "Physics"}
        dataset = pyg.datasets.Coauthor(
            root=pyg_root,
            name=name_map[dataset_name.lower()],
            pre_transform=transform,
        )
        dataset.name = f"Co{name_map[dataset_name.lower()]}"
        dataset.num_tasks = 1
        
        # Create 8-1-1 split for node classification
        data = dataset[0]
        num_nodes = data.num_nodes
        indices = torch.randperm(num_nodes)
        train_size = int(0.8 * num_nodes)
        val_size = int(0.1 * num_nodes)

        train_mask = torch.ones(num_nodes, dtype=torch.bool)
        train_mask[indices[train_size:]] = False
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask[indices[train_size : train_size + val_size]] = True
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask[indices[train_size + val_size :]] = True
        
        new_data = Data(x=data.x,
                        edge_index=data.edge_index, 
                        y=data.y, 
                        train_mask=train_mask, 
                        val_mask=val_mask, 
                        test_mask=test_mask)
        dataset._data = new_data

    elif dataset_name.lower() in ["chameleon", "squirrel"]:
        name_map = {"chameleon": "chameleon", "squirrel": "squirrel"}
        dataset = pyg.datasets.WikipediaNetwork(
            root=pyg_root,
            name=name_map[dataset_name.lower()],
            pre_transform=transform,
        )
        dataset.name = name_map[dataset_name.lower()].capitalize()
        dataset.num_tasks = 1

        data = dataset[0]
        num_nodes = data.num_nodes

        # these supply predefined masks, choose one of them
        mask = torch.randint(0, data.train_mask.size(1), (1,)).item()
        new_data = Data(x=data.x,
                        edge_index=data.edge_index,
                        y=data.y,
                        train_mask=data.train_mask[:, mask],
                        val_mask=data.val_mask[:, mask],
                        test_mask=data.test_mask[:, mask])
        dataset._data = new_data

    elif dataset_name.lower() == "wikics":
        dataset = pyg.datasets.WikiCS(
            root=pyg_root,
            pre_transform=transform,
        )
        dataset.name = "WikiCS"
        dataset.num_tasks = 1
        
        # WikiCS has predefined train/val/test masks
        data = dataset[0]

        # this dataset has multiple masks, choose one of them
        mask = torch.randint(0, data.train_mask.size(1), (1,)).item()
        new_data = Data(x=data.x,
                        edge_index=data.edge_index,
                        y=data.y,
                        train_mask=data.train_mask[:, mask],
                        val_mask=data.val_mask[:, mask],
                        test_mask=data.test_mask[:])
        dataset._data = new_data

    elif dataset_name.lower() in ["computers", "photo"]:
        name_map = {"computers": "Computers", "photo": "Photo"}
        dataset = pyg.datasets.Amazon(
            root=pyg_root,
            name=name_map[dataset_name.lower()],
            pre_transform=transform,
        )
        dataset.name = name_map[dataset_name.lower()]
        dataset.num_tasks = 1
        
        # Create 8-1-1 split for node classification
        data = dataset[0]
        num_nodes = data.num_nodes
        indices = torch.randperm(num_nodes)
        train_size = int(0.8 * num_nodes)
        val_size = int(0.1 * num_nodes)

        train_mask = torch.ones(num_nodes, dtype=torch.bool)
        train_mask[indices[train_size:]] = False
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask[indices[train_size : train_size + val_size]] = True
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask[indices[train_size + val_size :]] = True
        
        new_data = Data(x=data.x, 
                        edge_index=data.edge_index, 
                        y=data.y, 
                        train_mask=train_mask, 
                        val_mask=val_mask, 
                        test_mask=test_mask)
        dataset._data = new_data

    elif dataset_name.upper() in TUDATASETS:

        transform = T.Compose(transforms)

        dataset = pyg.datasets.TUDataset(
            root=pyg_root,
            name=dataset_name.upper(),
            pre_transform=transform,
            use_node_attr=True,
            use_edge_attr=False,
            force_reload=force_reload,
        )
        
        dataset.name = dataset_name.upper()
        dataset.num_tasks = 1

        total_size = len(dataset)
        train_size = int(0.8 * total_size)
        val_size = int(0.1 * total_size)

        # Create random 8-1-1 split
        indices = torch.randperm(total_size)
        train_indices = indices[:train_size]
        val_indices = indices[train_size : train_size + val_size]
        test_indices = indices[train_size + val_size :]

        dataset.__idx_split = {
            "train": train_indices,
            "valid": val_indices,
            "test": test_indices,
        }
        dataset.get_idx_split = lambda: dataset.__idx_split

    else:
        raise NotImplementedError(f"Missing support for PyG datasets like {dataset_name}")

    print(f"Loaded {dataset_name} dataset")

    return dataset


def load_dataset(dataset_name: str, root: str, **kwargs) -> Dataset:
    """
    Load a dataset by name, supporting both OGB and PyG datasets.

    Args:
        dataset_name (str): Name of the dataset (e.g., 'ogbg-molhiv', 'ogbn-arxiv', 'QM9')
        root (str): Root directory path for storing datasets
        **kwargs: Additional keyword arguments to pass to the specific loader function
    Returns:
        Dataset: The loaded dataset
    """
    if dataset_name.startswith("ogb"):
        return load_ogb(dataset_name, os.path.join(root, "ogb"), **kwargs)
    elif dataset_name in GRAPHBENCH_DATASETS:
        return load_graphbench(dataset_name, os.path.join(root, "graphbench"), **kwargs)
    else:
        return load_pyg(dataset_name, os.path.join(root, "pyg"), **kwargs)


def get_subgraph(data: Data, indices: Tensor, edge_index: Tensor) -> Data:
    """
    Extract a subgraph from a given graph `Data` object based on node indices.

    Args:
        data (Data): The full PyG graph data object.
        indices (Tensor): Node indices to include in the subgraph.
        edge_index (Tensor): Edge index of the original graph (shape [2, num_edges]).

    Returns:
        Data: A new PyG `Data` object containing:
            - Node features (if present in original graph)
            - Filtered and relabeled edges
            - Node labels (if present in original graph)
    """
    edge_index, _ = subgraph(indices, edge_index, relabel_nodes=True)
    return Data(
        x=data.x[indices] if data.x is not None else None,
        edge_index=edge_index,
        y=data.y[indices] if data.y is not None else None,
    )

class MaskedGraphSAINTNodeSampler(GraphSAINTNodeSampler):
    def _collate(self, data_list):
        assert len(data_list) == 1
        node_idx, adj = data_list[0]

        data = self.data.__class__()
        data.num_nodes = node_idx.size(0)
        data.node_idx = node_idx
        row, col, edge_idx = adj.coo()
        data.edge_index = torch.stack([row, col], dim=0)

        for key, item in self.data:
            if key in ['edge_index', 'num_nodes']:
                continue
            if isinstance(item, torch.Tensor) and item.size(0) == self.N:
                data[key] = item[node_idx]
            elif isinstance(item, torch.Tensor) and item.size(0) == self.E:
                data[key] = item[edge_idx]
            else:
                data[key] = item

        if self.sample_coverage > 0:
            data.node_norm = self.node_norm[node_idx]
            data.edge_norm = self.edge_norm[edge_idx]

        return data


def gen_dataset(data: Data, mask: Tensor) -> Data:
    """
    Generate a sub-dataset from the original dataset based on a mask.

    Args:
        data (Data): The original dataset.
        mask (Tensor): A boolean mask indicating which nodes to include.

    Returns:
        Dataset: A new dataset containing only the nodes specified by the mask.
    """
    return Data(x=data.x, y=data.y, edge_index=data.edge_index, mask=mask)    

def get_dataset_split(graph_dataset: Dataset, graph_level: bool, node_inductive: Optional[bool]=False) -> Tuple[Union[Dataset, Data], Union[Dataset, Data], Union[Dataset, Data]]:
    """
    Split a graph dataset into train, validation, and test sets.

    Handles both OGB graph-level datasets (e.g., `ogbg-*`) and
    node-level datasets (e.g., `ogbn-*`).

    Args:
        graph_dataset (Dataset): PyG dataset, typically from OGB. Must have `get_idx_split()` method.

    Returns:
        Tuple[Union[Dataset, Data], Union[Dataset, Data], Union[Dataset, Data]]:
            - train_dataset: Training portion of the dataset.
            - val_dataset: Validation portion of the dataset.
            - test_dataset: Test portion of the dataset.

    Raises:
        ValueError: If the dataset name is not recognized (not starting with 'ogbg' or 'ogbn').
    """

    if not graph_level and not node_inductive:  # transductive dataset
        train_dataset = val_dataset = test_dataset = graph_dataset[0]
    else:
        split = graph_dataset.get_idx_split()
        train_dataset = graph_dataset[split["train"]]
        val_dataset = graph_dataset[split["valid"]]
        test_dataset = graph_dataset[split["test"]]

    return train_dataset, val_dataset, test_dataset


class PromptsDataset(torch.utils.data.Dataset):
    """
    A PyTorch Dataset wrapper for embedded prompts or any collection of variable-length tensors.
    This dataset class provides a simple interface to work with pre-embedded prompts or any
    collection of tensors that may have different lengths. It's particularly useful for
    natural language processing tasks where sequences have varying lengths.
    Args:
        embedded_prompts: A collection (list, tuple, etc.) of tensors representing
                         embedded prompts or any variable-length tensor data.
    """

    def __init__(self, embedded_prompts):
        self.embedded_prompts = embedded_prompts
    
    def __len__(self):
        return len(self.embedded_prompts)
    
    def __getitem__(self, idx):
        return self.embedded_prompts[idx]


class GraphDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for graph classification tasks.

    This module handles dataset splitting, DataLoader creation, and sampling for
    class balancing. It supports both standard DataLoader and GraphSAINT-based
    samplers depending on the dataset type.
    """

    def __init__(self, graph_dataset, batch_size: int, graph_level: bool, num_steps: int=50, node_level_inductive: Optional[bool]=False):
        """
        Args:
            graph_dataset: The graph dataset (PyG InMemoryDataset format).
            batch_size (int): Number of graphs per batch.
            num_steps (int): Number of steps for GraphSAINT sampling.
        """
        super().__init__()
        self.graph_dataset = graph_dataset
        self.batch_size = batch_size
        self.num_steps = num_steps
        self.graph_level = graph_level
        self.node_level_inductive = node_level_inductive

        # Decide on which loader to use
        if self.graph_level:
            self.loader_cls = DataLoader
            self.loader_extra_args = {}
        else:
            self.loader_cls = GraphSAINTNodeSampler
            self.loader_extra_args = {"num_steps": self.num_steps}

    def setup(self, stage: str = None):
        """
        Split the dataset into train/validation/test sets.

        Args:
            stage (str, optional): Stage indicator ('fit', 'test', etc.).
        """
        self.train_dataset, self.val_dataset, self.test_dataset = (
            get_dataset_split(self.graph_dataset, self.graph_level, 
                              self.node_level_inductive)
        )

    def _make_loader(self, dataset, shuffle: bool = False):
        """
        Internal helper to build a dataloader with the correct arguments.

        Args:
            dataset: Subset of the dataset (train/val/test).
            shuffle (bool): Whether to shuffle the data (only valid for DataLoader).

        Returns:
            DataLoader or GraphSAINTNodeSampler instance.
        """
        return self.loader_cls(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle if self.loader_cls is DataLoader else None,
            num_workers=4,
            pin_memory=True,
            **self.loader_extra_args,
        )

    def train_dataloader(self):
        """
        Return the DataLoader for the training set with appropriate sampler.

        Returns:
            DataLoader or GraphSAINTNodeSampler.
        """
        return self._make_loader(self.train_dataset, shuffle=True)

    def val_dataloader(self):
        """
        Return the DataLoader for the validation set.

        Returns:
            DataLoader or GraphSAINTNodeSampler.
        """
        return self._make_loader(self.val_dataset, shuffle=False)

    def test_dataloader(self):
        """
        Return the DataLoader for the test set.
        
        Returns:
            DataLoader or GraphSAINTNodeSampler.
        """
        return self._make_loader(self.test_dataset, shuffle=False)

class GraphPromptDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for graph classification tasks with prompt-based sampling.

    This module handles dataset splitting, DataLoader creation, and sampling for
    class balancing using a prompt-based approach.
    """

    def __init__(self, cfg: OmegaConf, graph_dataset):

        super().__init__()

        # Accept graph dataset as parameter
        self.graph_dataset = graph_dataset
        self.graph_batch_size = cfg.train.batch_size
        self.is_graph_level = cfg.graph_level
        self.node_level_inductive = cfg.data.node_inductive

        extra_features = cfg.extra_features

        self.prompts_batch_size = cfg.train.batch_size  # can be separated in the future
        self.prompts_random = extra_features.random
        
        if extra_features.random:
            self.prompts_random = extra_features.random_dist
        else:
            self.prompts_random = ""  # acts as False

        self.prompts_device = get_device(cfg)

        self.sentence_embedding = getattr(extra_features, 'sentence_embedding', False)
        self.pooling_strategy = getattr(extra_features, 'pooling_strategy', 'mean')
        self.normalize = getattr(extra_features, 'normalize', False)

        # Set up extra features, prompts or random
        if not self.prompts_random:
            assert extra_features.llm, "If prompts are not random, a Hugging Face LLM model must be specified."
            assert extra_features.prompts_path, "If prompts are not random, a prompts file must be specified."

            self.prompts_llm = extra_features.llm
            self.prompts_file = extra_features.prompts_path
            self.prompts_cache_dir = extra_features.embedded_prompts_cache_dir
            self.random_shape = ()
        else:
            self.prompts_llm = ""
            self.prompts_file = ""
            self.prompts_cache_dir = None
            self.random_shape = (extra_features.random_batch_size, extra_features.random_length, extra_features.random_channels)
            
        self._loader_kwargs = {}
        # determine graph data loader
        if self.is_graph_level:
            self.loader_cls = DataLoader
        else:
            self.loader_cls = GraphSAINTNodeSampler
            self._loader_kwargs["num_steps"] = cfg.train.num_steps

    def prepare_data(self):
        """Download and prepare the dataset. Executed once on the main process."""
        # Graph dataset is now passed as parameter, no need to load it here

        # Prepare prompts dataset
        if self.prompts_random:
            
            if self.prompts_random == "uniform":
                sample_fn = torch.rand
            elif self.prompts_random == "normal":
                sample_fn = torch.randn
            else:
                raise ValueError(f"Unsupported random distribution: {self.prompts_random}")
            
            self.prompts_dataset = TensorDataset(sample_fn(*self.random_shape))
        else:
            self.prompts_dataset = self._load_prompts(self.prompts_file)

    def setup(self, stage=None):
        """Split the dataset into train/validation/test sets. Executed on every DDP process."""

        # Graph dataset split
        ds_g_train, ds_g_val, ds_g_test = get_dataset_split(self.graph_dataset,
                                                            self.is_graph_level,
                                                            self.node_level_inductive)
        self.graph_train_dataset = ds_g_train
        self.graph_val_dataset = ds_g_val
        self.graph_test_dataset = ds_g_test

        # Prompt dataset split
        # Create random 8-1-1 split for prompt dataset
        total_size = len(self.prompts_dataset)
        train_size = int(0.8 * total_size)
        val_size = int(0.1 * total_size)

        indices = torch.randperm(total_size)
        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]

        prompts_split = {
            "train": train_indices,
            "valid": val_indices,
            "test": test_indices
        }
        self.prompts_train_dataset = Subset(self.prompts_dataset, prompts_split["train"])
        self.prompts_val_dataset = Subset(self.prompts_dataset, prompts_split["valid"])
        self.prompts_test_dataset = Subset(self.prompts_dataset, prompts_split["test"])
        
    def _make_graph_loader(self, dataset, shuffle: bool = False):
        """
        Internal helper to build a dataloader with the correct arguments.

        Args:
            dataset: Subset of the dataset (train/val/test).
            shuffle (bool): Whether to shuffle the data (only valid for DataLoader).

        Returns:
            DataLoader or GraphSAINTNodeSampler instance.
        """
        
        shuffle = shuffle and self.loader_cls is DataLoader
        return self.loader_cls(
            dataset,
            batch_size=self.graph_batch_size,
            shuffle=shuffle,
            num_workers=4,
            pin_memory=True,
            **self._loader_kwargs,
        )


    def _load_prompts(self, prompts_file) -> PromptsDataset:
        """
        Load prompts from a JSON file and prepare them as a tensor dataset.
        
        This method uses intelligent caching to avoid redundant LLM embedding calls:
        - Checks for cached embeddings based on prompts file and model name
        - Compares timestamps to detect if prompts file has been updated
        - Loads cached embeddings if fresh, or generates and caches new ones if needed
        
        Returns:
            PromptsDataset: A dataset containing the embedded prompts ready for use in data loading.
        
        Notes:
            - Uses load_or_embed_prompts which handles caching automatically
            - Cache directory is configured via self.prompts_cache_dir
            - If cache_dir is None, caching is disabled and embeddings are always generated
        """

        embedded_prompts = load_or_embed_prompts(
            prompts_file=prompts_file,
            hf_model=self.prompts_llm,
            device=self.prompts_device,
            cache_dir=self.prompts_cache_dir,
            sentence_embedding=self.sentence_embedding,
            pooling_strategy=self.pooling_strategy,
            normalize=self.normalize,
        )

        dataset = PromptsDataset(embedded_prompts)
        return dataset

    def train_dataloader(self) -> List[Union[DataLoader, TorchDataLoader]]:
        """
        Creates and returns training data loaders for both graph and prompt datasets.
        This method sets up two DataLoader instances:
        1. Graph data loader with shuffling enabled
        2. Prompt data loader with random sampling (with replacement) to match 
           the number of samples in the graph dataset
        Returns:
            list: A list containing two DataLoader objects [graph_dl, prompts_dl]
                - graph_dl: DataLoader for graph training dataset with shuffling
                - prompts_dl: DataLoader for prompt training dataset with random sampling
        Note:
            Both data loaders use the same batch size and number of workers 
            (CPU count divided by 3).
        """

        graph_dl = self._make_graph_loader(self.graph_train_dataset, shuffle=True)
        
        if self.is_graph_level:
            prompts_batch_size = self.prompts_batch_size
            num_prompt_samples = len(self.graph_train_dataset)
        else:
            prompts_batch_size = 1  # for node-level, use batch size of 1 for prompts
            num_prompt_samples = len(graph_dl)


        prompts_sm = RandomSampler(self.prompts_train_dataset,
                                  replacement=True,
                                  num_samples=num_prompt_samples)
        prompts_dl = TorchDataLoader(
            self.prompts_train_dataset,
            batch_size=prompts_batch_size,
            num_workers=4,
            sampler=prompts_sm,
            collate_fn=collate_prompts,
            pin_memory=True  
        )

        combined_dl = MultiDataLoader(graph_dl, prompts_dl)

        return combined_dl

    def val_dataloader(self) -> List[Union[DataLoader, TorchDataLoader]]:
        """Return the DataLoaders for the validation sets."""
        graph_dl = self._make_graph_loader(self.graph_val_dataset)
        
        # Determine the graph dataset size
        if self.is_graph_level:
            graph_ds_size = len(self.graph_val_dataset)
            prompts_batch_size = self.prompts_batch_size
        else:
            graph_ds_size = len(graph_dl)
            prompts_batch_size = 1  # for node-level, use batch size of 1 for prompts

        # Deterministic list of prompt indices with the size of the graph dataset
        indices = torch.arange(len(self.prompts_val_dataset)).tolist()
        indices *= graph_ds_size // len(self.prompts_val_dataset) + 1
        indices = indices[:graph_ds_size]

        prompts_dl = TorchDataLoader(
            self.prompts_val_dataset,
            batch_size=prompts_batch_size,
            shuffle=False,
            num_workers=4,
            sampler=indices,  # Use the deterministic indices for sampling
            collate_fn=collate_prompts
        )

        combined_dl = MultiDataLoader(graph_dl, prompts_dl)

        return combined_dl

    def test_dataloader(self) -> List[Union[DataLoader, TorchDataLoader]]:
        """Return the DataLoaders for the test sets."""
        graph_dl = self._make_graph_loader(self.graph_test_dataset)
        
        # Determine the graph dataset size
        if self.is_graph_level:
            graph_ds_size = len(self.graph_test_dataset)
            prompts_batch_size = self.prompts_batch_size
        else:
            graph_ds_size = len(graph_dl)
            prompts_batch_size = 1  # for node-level, use batch size of 1 for prompts

        # Deterministic list of prompt indices with the size of the graph dataset
        indices = torch.arange(len(self.prompts_test_dataset)).tolist()
        indices *= graph_ds_size // len(self.prompts_test_dataset) + 1
        indices = indices[:graph_ds_size]

        prompts_dl = TorchDataLoader(
            self.prompts_test_dataset,
            batch_size=prompts_batch_size,
            shuffle=False,
            num_workers=4,
            sampler=indices,  # Use the deterministic indices for sampling
            collate_fn=collate_prompts
        )

        combined_dl = MultiDataLoader(graph_dl, prompts_dl)

        return combined_dl
