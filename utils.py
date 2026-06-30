import os
import torch
from typing import Optional, Tuple, Union, Any, Dict
import torch.nn.functional as F
from omegaconf import OmegaConf
from lightning.pytorch.strategies import DDPStrategy, SingleDeviceStrategy
import torchmetrics
from transformers import AutoConfig
from ogb.graphproppred import Evaluator as GEvaluator
from ogb.nodeproppred import Evaluator as NEvaluator
from torchmetrics.functional import accuracy as tm_accuracy

def get_device(cfg: OmegaConf, rank: Optional[int] = None) -> torch.device:
    """
    Returns the appropriate device based on the configuration.
    
    Args:
        cfg (OmegaConf): Configuration object containing runtime options.
    
    Returns:
        torch.device: The device to be used for training.
    """
    if cfg.debug:
        return torch.device("cpu")
    elif torch.cuda.is_available():
        return torch.device(f"cuda:{rank}" if rank is not None else "cuda")
    else:
        return torch.device("cpu")

def set_strategy(cfg: OmegaConf):
    """
    Configures and returns the appropriate strategy based on the provided configuration.

    Args:
        cfg (OmegaConf): Configuration object containing runtime options, including 'debug' mode.

    Returns:
        Union[SingleDeviceStrategy, DDPStrategy]: Returns SingleDeviceStrategy if in debug mode
        or only one GPU is available, otherwise returns a DDPStrategy instance for multi-GPU training.
    """
    if cfg.debug:
        strategy = SingleDeviceStrategy(device=torch.device("cpu"), accelerator="cpu")
    else:
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            if gpu_count == 1:
                # Use SingleDeviceStrategy for single GPU
                strategy = SingleDeviceStrategy(device="cuda:0", accelerator="gpu")
            else:
                # Use DDP for multiple GPUs
                accelerator = "gpu"
                devices = [
                    torch.device(f"cuda:{i}") for i in range(gpu_count)
                ]
                strategy = DDPStrategy(accelerator=accelerator, parallel_devices=devices, process_group_backend="nccl")
        else:
            # No GPU available, use CPU
            strategy = SingleDeviceStrategy(device="cpu", accelerator="cpu")

    return strategy

def get_extra_features_dim(cfg: OmegaConf) -> int:
    """
    Get the dimension of the extra features tensor.
    Args:
        cfg (OmegaConf): The configuration object containing model settings.
    Returns:
        int: The dimension of the extra features tensor.
    """
    # Using random extra features
    if cfg.extra_features.random:
        return cfg.extra_features.random_channels

    # Using LLM embeddings
    config = AutoConfig.from_pretrained(cfg.extra_features.llm)
    return config.hidden_size


def is_main_process() -> bool:
    """
    Check if the current process is the main process in distributed training.
    
    Returns:
        bool: True if this is the main process (rank 0) or if distributed training
              is not initialized, False otherwise.
    """
    return not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0


def average_tensor(t: torch.Tensor) -> torch.Tensor:
    """
    Average a tensor across all processes in distributed training.
    
    Args:
        t (torch.Tensor): The tensor to average across processes.
        
    Returns:
        torch.Tensor: The averaged tensor. If distributed training is not initialized,
                     returns the original tensor unchanged.
    """
    if not torch.distributed.is_initialized():
        return t
    
    rt = t.clone()
    torch.distributed.all_reduce(rt, op=torch.distributed.ReduceOp.SUM)
    rt /= torch.distributed.get_world_size()
    return rt


def initialize_distributed() -> int:
    """
    Initialize distributed training and set the current CUDA device.
    
    Returns:
        int: The local rank of the current process.
        
    Raises:
        KeyError: If the LOCAL_RANK environment variable is not set.
        RuntimeError: If CUDA device setting or distributed initialization fails.
    """
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group(backend="nccl", init_method="env://")
    return local_rank


def _handle_nan_labels(
    predictions: torch.Tensor, labels: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Handle NaN values in labels by replacing them with 1.0.
    The predictions corresponding to these NaN labels are set to a high value (1000.0) so that they do not contribute to the loss.
    Args:
        predictions (torch.Tensor): Model predictions - positive class logits.
        labels (torch.Tensor): Ground truth labels - assumed to contain NaN values.
    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Corrected predictions and labels.
    """

    nan_mask = torch.isnan(labels)
    labels_corrected = torch.where(nan_mask, torch.tensor(1.0, device=labels.device, dtype=labels.dtype), labels)
    preds_corrected = torch.where(~nan_mask, predictions, torch.full_like(predictions, 1000.0))
    return preds_corrected, labels_corrected


def forward_pass_graph_level(
    model, graphs_batch, extra_features: torch.Tensor, graph_level=True
) -> torch.Tensor:
    """
    Forward pass of the model with text enrichment.

    Args:
        model: The model instance.
        graphs_batch (torch_geometric.data.Data): Batch of graph data.
        extra_features (torch.Tensor): Text embeddings for the batch.
        graph_level (bool): If True, returns output for the virtual nodes only.

    Returns:
        torch.Tensor: Model output logits.
            - For binary classification: [batch_size, num_tasks] 
            - For multi-class classification: [batch_size, num_tasks, num_classes]
    """
    
    out = model(graphs_batch, extra_features)  # [num_nodes, out_channels]

    # Select the output corresponding to the virtual nodes
    if graph_level:
        virtual_node_indices = torch.tensor(
            [ptr.item() - 1 for ptr in graphs_batch.ptr[1:]], device=out.device
        )
        out = out[virtual_node_indices]  # [batch_size, out_channels]
        
        # For multi-class classification (num_classes > 2), reshape to [batch_size, num_tasks, num_classes]
        # For binary classification (num_classes = 2), keep as [batch_size, num_tasks] with one logit per task
        if out.size(-1) != graphs_batch.y.size(-1):
            # Assume multi-class: reshape to [batch_size, num_tasks, num_classes]
            num_tasks = graphs_batch.y.size(-1) if graphs_batch.y.dim() > 1 else 1
            num_classes = out.size(-1) // num_tasks
            out = out.view(out.size(0), num_tasks, num_classes).squeeze()  # in case num_tasks=1, squeeze to [batch_size, num_classes]

    return out


def evaluate_results(
    evaluator: Union[GEvaluator, NEvaluator],
    labels: torch.Tensor,
    preds: torch.Tensor,
    binary_classification: bool = False,
    regression: bool = False
) -> Dict[str, Any]:
    """
    Evaluate model predictions using the provided OGB evaluator.

    For graph-level tasks, predictions and labels are passed directly.
    For node-level tasks, predictions are converted to class indices
    and reshaped to match evaluator requirements.

    Args:
        evaluator (Union[GEvaluator, NEvaluator]): OGB evaluator instance.
        labels (torch.Tensor): Ground-truth labels.
            - Graph-level: shape [num_graphs]
            - Node-level: shape [num_nodes]
        preds (torch.Tensor): Model predictions.
            - Graph-level: shape [num_graphs, num_classes]
            - Node-level: shape [num_nodes, num_classes]
        binary_classification (bool): True if the task is binary classification,
                                       False for multi-class classification.

    Returns:
        Dict[str, Any]: Evaluation results as returned by the OGB evaluator.
    """
    if binary_classification or regression:
        res = evaluator.eval({"y_true": labels, "y_pred": preds})
    else:
        res = evaluator.eval({
            "y_true": labels.unsqueeze(-1),
            "y_pred": preds.argmax(dim=-1).unsqueeze(-1)
        })
    return res


class MAEEvaluator(object):
    """
    Custom evaluator for computing Mean Absolute Error (MAE) between predicted and true labels.
    """

    def __init__(self):
        pass

    def eval(self, input_dict):
        """
        Evaluate the MAE given the predictions and true labels.

        Args:
            input_dict (dict): A dictionary with the following keys:
                - 'y_true' (torch.Tensor): True labels.
                - 'y_pred' (torch.Tensor): Predicted labels.

        Returns:
            dict: A dictionary containing the MAE score with key 'mae'.
        """
        y_true = input_dict["y_true"]
        y_pred = input_dict["y_pred"]

        # Compute MAE
        mae = torch.mean(torch.abs(y_true - y_pred)).item()

        return {"mae": mae}

class AccEvaluator(object):
    """
    Evaluator using torchmetrics for accuracy calculation.

    Uses torchmetrics.functional.accuracy for a single-call evaluation.
    This class is a thin wrapper that mirrors the MAEEvaluator/AccuracyEvaluator
    API and returns {'accuracy': float}.
    """
    def __init__(self, num_classes: int = None):
        # num_classes is optional and used for explicit multiclass tasks
        self.num_classes = num_classes

    def eval(self, input_dict):
        y_true = input_dict["y_true"]
        y_pred = input_dict["y_pred"]

        if not torch.is_tensor(y_true):
            y_true = torch.tensor(y_true)
        if not torch.is_tensor(y_pred):
            y_pred = torch.tensor(y_pred)

        y_true = y_true.squeeze()
        y_pred = y_pred.squeeze()

        # Multiclass
        if self.num_classes is not None and self.num_classes > 2 or y_pred.dim() > 1 and y_pred.size(-1) > 1:
            acc = tm_accuracy(y_pred, y_true.long(), task="multiclass", num_classes=(self.num_classes or y_pred.size(-1)))
        else:
            # Binary
            if y_pred.dtype.is_floating_point and ((y_pred < 0).any() or (y_pred > 1).any()):
                probs = torch.sigmoid(y_pred)
            else:
                probs = y_pred
            preds = (probs >= 0.5).long()
            acc = tm_accuracy(preds, y_true.long(), task="binary")

        return {"acc": float(acc.item())}
    
class RSEEvaluator(object):
    """
    Evaluator using torchmetrics for Relative Squared Error (RSE) calculation.

    Uses torchmetrics.functional.relative_squared_error for a single-call evaluation.
    This class is a thin wrapper that mirrors the MAEEvaluator API
    and returns {'rse': float}.
    """
    def __init__(self):
        pass

    def eval(self, input_dict):
        y_true = input_dict["y_true"]
        y_pred = input_dict["y_pred"]

        if not torch.is_tensor(y_true):
            y_true = torch.tensor(y_true)
        if not torch.is_tensor(y_pred):
            y_pred = torch.tensor(y_pred)

        y_true = y_true.squeeze()
        y_pred = y_pred.squeeze()

        rse = torchmetrics.functional.relative_squared_error(y_pred, y_true)

        return {"rse": float(rse.item())}


def get_criterion(graph_level: bool, dataset_name: Optional[str] = "") -> torch.nn.Module:
    """
    Returns the appropriate loss criterion based on the input parameters.
    Args:
        graph_level (bool): A flag indicating whether the task is at the graph level.
                            If True, a binary cross-entropy loss is used for graph-level tasks.
                            If False, a cross-entropy loss is used for node-level tasks.
        dataset_name (Optional[str]): The name of the dataset. If the dataset name is "ogbg-ppa",
                                      a cross-entropy loss is used regardless of the `graph_level` flag.
    Returns:
        torch.nn.Module: The loss criterion to be used for the task.
    """
   
    _dataset_name = dataset_name.lower() if dataset_name else ""

    if _dataset_name in ["ogbg-ppa", "enzymes", "reddit-multi-5k", "reddit-multi-12k", "imdb-multi"]:
        return torch.nn.CrossEntropyLoss(reduction="mean")
    
    if _dataset_name in ["qm9", "zinc"] or \
        _dataset_name.startswith("electronic_circuit") or \
        _dataset_name.startswith("bluesky_"):
        return torch.nn.MSELoss(reduction="mean")

    return (
        torch.nn.BCEWithLogitsLoss(reduction="mean")
        if graph_level
        else torch.nn.CrossEntropyLoss(reduction="mean")
    )
