import torch
from omegaconf import OmegaConf
import lightning as pl
import torch.nn.functional as F
from ogb.graphproppred import Evaluator as GEvaluator
from ogb.nodeproppred import Evaluator as NEvaluator
from utils import (forward_pass_graph_level, evaluate_results, get_criterion, 
                   get_criterion, MAEEvaluator, AccEvaluator, RSEEvaluator)

def get_evaluator(name: str):
    """
    Return the appropriate OGB evaluator based on the dataset name.

    For graph-level tasks (`ogbg-*`), this returns a `GEvaluator`.
    For node-level tasks (`ogbn-*`), this returns a `NEvaluator`.

    Args:
        name (str): The name of the dataset (e.g., "ogbg-molhiv" or "ogbn-arxiv").

    Returns:
        Union[GEvaluator, NEvaluator]: An evaluator instance corresponding
        to the dataset type.
    """
    _name = name.lower()
    
    if _name.startswith("ogbg"):
        return GEvaluator(name=name)
    elif _name.startswith("ogbn"):
        return NEvaluator(name=name)
    elif _name in ["qm9", "zinc", "pcqm4mv2", "pcqm4m"] or \
         _name.startswith("bluesky_"):
        return MAEEvaluator()
    elif _name in ["mutag", "proteins", "nci1", "nci109", "reddit-binary", "imdb-binary"]:
        return AccEvaluator()
    elif _name in ["imdb-multi", "pubmed"]:
        return AccEvaluator(num_classes=3)
    elif _name in ["chameleon", "squirrel"]:
        return AccEvaluator(num_classes=5)
    elif _name in ["enzymes"]:
        return AccEvaluator(num_classes=6)
    elif _name in ["photo"]:
        return AccEvaluator(num_classes=8)
    elif _name in ["reddit-multi-5k", "cophysics", "wikics"]:
        return AccEvaluator(num_classes=10)
    elif _name  in ["reddit-multi-12k", "computers"]:
        return AccEvaluator(num_classes=11)
    elif _name in ["cocs"]:
        return AccEvaluator(num_classes=15)
    elif _name.startswith("electronic_circuit"):
        return RSEEvaluator()
    else:
        raise ValueError(f"Unsupported dataset name: {name}")
    

class TrainerModule(pl.LightningModule):
    """
    PyTorch Lightning module for training, validating, and testing a
    Vanilla GCN model on graph classification tasks using the OGB dataset.

    This module handles:
    - Forward propagation through the model
    - Loss computation using BCEWithLogitsLoss
    - Metric evaluation via the OGB Evaluator
    - Logging of metrics and loss per phase
    - Optimizer and LR scheduler configuration
    """

    def __init__(
        self,
        model: torch.nn.Module,
        graph_dataset,
        cfg: OmegaConf,
    ):
        """
        Initialize the Lightning module.

        Args:
            model (torch.nn.Module): The GCN model used for graph classification.
            extra_features (torch.Tensor): Additional node features to be appended to graphs.
            graph_dataset (GraphPropPredDataset): Dataset object containing graphs and labels.
            cfg (OmegaConf): Hydra configuration object containing training hyperparameters and settings.
        """
        super().__init__()
        self.cfg = cfg
        self.graph_dataset = graph_dataset
        self.graph_level = cfg.graph_level
        self.node_level_inductive = cfg.data.node_inductive
        self.model = model
        self.criterion = get_criterion(self.graph_level, graph_dataset.name)
        self.evaluator = get_evaluator(name=cfg.dataset)

        self.train_preds = []
        self.train_labels = []
        self.val_preds = []
        self.val_labels = []
        self.test_preds = []
        self.test_labels = []

        self.train_loss = torch.tensor(0.0, device=self.device)
        self.val_loss = torch.tensor(0.0, device=self.device)
        self.test_loss = torch.tensor(0.0, device=self.device)

    def forward(self, graphs_batch, extra_features, mask: torch.Tensor = None):
        """
        Forward pass through the model with additional features.

        Args:
            graphs_batch: A batch of graph samples from the dataloader.
            extra_features (torch.Tensor): Additional node features for input graphs.
            mask (torch.Tensor, optional): Mask tensor for selecting specific nodes for node-level tasks.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - Loss value for the batch
                - Predicted logits for the positive class
                - Ground-truth labels
        """
        pred = forward_pass_graph_level(
            self.model, 
            graphs_batch, 
            extra_features, 
            graph_level=self.graph_level
        )

        labels = graphs_batch.y
        
        # preprocess labels for loss computation
        if isinstance(self.criterion, torch.nn.BCEWithLogitsLoss):
            labels = labels.float()
        else:
            labels = labels.squeeze()

        # select phase-specific nodes for node-level tasks
        if mask is not None:  
            labels = labels[mask]
            pred = pred[mask]

        # Apply NaN handling only for loss computation (original tensors preserved for evaluation)
        nan_mask = labels == labels
        loss = self.criterion(pred[nan_mask], labels[nan_mask])

        return loss, pred, labels

    def _evaluate_and_log(
        self,
        preds_list: list[torch.Tensor],
        labels_list: list[torch.Tensor],
        loss: torch.Tensor,
        phase: str,
        dataset_size: int,
    ) -> None:
        """
        Common evaluation logic for validation and test phases.

        Args:
            preds_list (list[torch.Tensor]): List of prediction tensors to concatenate.
            labels_list (list[torch.Tensor]): List of label tensors to concatenate.
            loss (torch.Tensor): Accumulated loss for the epoch.
            phase (str): Phase name ('val' or 'test') for logging.
            dataset_size (int): Size of the dataset for loss averaging.
        """
        preds = torch.cat(preds_list) if preds_list else torch.tensor([])  # Keep on GPU
        labels = torch.cat(labels_list) if labels_list else torch.tensor([])  # Keep on GPU

        # Handle empty predictions/labels
        if preds.numel() <= 0 or labels.numel() <= 0:
            return
        
        res = evaluate_results(self.evaluator, 
                               labels, 
                               preds, 
                               binary_classification=isinstance(self.criterion, torch.nn.BCEWithLogitsLoss),
                               regression=isinstance(self.criterion, 
                                          (torch.nn.MSELoss, torch.nn.L1Loss)))
        score = res[self.cfg.train.score_key]
        avg_loss = loss / dataset_size

        self.log(f"{phase}_score", score, prog_bar=True, sync_dist=True)
        self.log(f"{phase}_score", score, prog_bar=True, sync_dist=True, on_epoch=True)
        self.log(f"{phase}_loss", avg_loss, prog_bar=True, sync_dist=True, on_epoch=True)
        # If applicable, log attn_weight during training
        if phase == 'train':
            if hasattr(self.model, 'layers'):
                for i, layer in enumerate(self.model.layers):
                    if hasattr(layer, 'mca_layer') and hasattr(layer.mca_layer, 'cross_attention'):
                        mha = layer.mca_layer.cross_attention
                        embed_dim = mha.embed_dim
                        v_proj = mha.in_proj_weight[2*embed_dim: , :].detach()
                        out_proj = mha.out_proj.weight.detach()
                        v_proj_norm = torch.norm(v_proj, p='fro')
                        out_proj_norm = torch.norm(out_proj, p='fro')
                        attn_weight = v_proj_norm * out_proj_norm
                        self.log(f"attn scalers/attn_weight_l{i}",
                                 attn_weight,
                                 sync_dist=True)
                    if hasattr(layer, 'mca_layer') and hasattr(layer.mca_layer, 'ca_scaler'):
                        self.log(f"attn scalers/ca_scaler_l{i}",
                                 layer.mca_layer.ca_scaler.detach(),
                                 sync_dist=True)
            # Log the learning rate
            lr = self.trainer.optimizers[0].param_groups[0]['lr']
            self.log("learning_rate", lr, sync_dist=True)

    def on_train_epoch_start(self):
        """Reset training loss accumulator at the start of each training epoch."""
        self.train_loss = torch.tensor(0.0, device=self.device)
        self.model.train()

    def training_step(self, batch, batch_idx):
        """
        Perform a single training step.

        Args:
            batch: A batch of training data.
            batch_idx (int): Index of the batch.

        Returns:
            torch.Tensor: Loss computed for the current batch.
        """

        # Using GraphPromptDataModule
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            graph_batch, extra_batch = batch
        else:
            graph_batch = batch
            extra_batch = None

        # Node level task: use transductive mask 
        if not self.graph_level and not self.node_level_inductive:
            mask = graph_batch.train_mask
        else:
            mask = None
        loss, pred, labels = self.forward(graph_batch, extra_batch, mask=mask)
        
        self.train_loss += loss.detach()
        self.train_preds.append(pred.detach())  # Keep on GPU
        self.train_labels.append(labels.detach())  # Keep on GPU
        return loss

    def on_train_epoch_end(self):
        """Log average training loss at the end of the epoch."""
        self._evaluate_and_log(
            self.train_preds,
            self.train_labels,
            self.train_loss,
            "train",
            len(self.trainer.train_dataloader)
        )
        # Clear predictions and labels for next epoch
        self.train_preds.clear()
        self.train_labels.clear()

    def on_validation_epoch_start(self):
        """Initialize/reset validation-related accumulators at the start of the validation epoch."""
        self.val_loss = torch.tensor(0.0, device=self.device)
        self.model.eval()

    def validation_step(self, batch, batch_idx):
        """
        Perform a single validation step.

        Args:
            batch: A batch of validation data.
            batch_idx (int): Index of the batch.
        """
        # Using GraphPromptDataModule
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            graph_batch, extra_batch = batch
        else:
            graph_batch = batch
            extra_batch = None
        if not self.graph_level and not self.node_level_inductive:
            mask = graph_batch.val_mask
        else:
            mask = None
        loss, pred, labels = self.forward(graph_batch, extra_batch, mask=mask)

        self.val_loss += loss.detach()
        self.val_preds.append(pred.detach())  # Keep on GPU
        self.val_labels.append(labels.detach())  # Keep on GPU

    def on_validation_epoch_end(self):
        """
        Aggregate predictions and labels, compute evaluation metric,
        and log validation score and loss.
        """
        self._evaluate_and_log(
            self.val_preds, 
            self.val_labels, 
            self.val_loss, 
            "val", 
            len(self.trainer.val_dataloaders)
        )
        # Clear predictions and labels for next epoch
        self.val_preds.clear()
        self.val_labels.clear()

    def on_test_epoch_start(self):
        """Initialize/reset test-related accumulators at the start of the test epoch."""
        self.test_loss = torch.tensor(0.0, device=self.device)
        self.model.eval()

    def test_step(self, batch, batch_idx):
        """
        Perform a single test step.

        Args:
            batch: A batch of test data.
            batch_idx (int): Index of the batch.
        """
        # Using GraphPromptDataModule
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            graph_batch, extra_batch = batch
        else:
            graph_batch = batch
            extra_batch = None

        # Node level task: use transductive mask
        if not self.graph_level and not self.node_level_inductive:
            mask = graph_batch.test_mask
        else:
            mask = None
        loss, pred, labels = self.forward(graph_batch, extra_batch, mask=mask)

        self.test_loss += loss.detach()
        self.test_preds.append(pred.detach())  # Keep on GPU
        self.test_labels.append(labels.detach())  # Keep on GPU

    def on_test_epoch_end(self):
        """
        Aggregate test predictions and labels, compute evaluation metric,
        and log test score and loss.
        """
        self._evaluate_and_log(
            self.test_preds, 
            self.test_labels, 
            self.test_loss, 
            "test", 
            len(self.trainer.test_dataloaders)
        )
        # Clear predictions and labels after test
        self.test_preds.clear()
        self.test_labels.clear()

    def configure_optimizers(self):
        """
        Set up the optimizer and learning rate scheduler.

        Returns:
            dict: Dictionary containing optimizer and LR scheduler config for PyTorch Lightning.
        """
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.cfg.train.learning_rate,
            weight_decay=self.cfg.train.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=self.cfg.train.lr_scheduler_factor,
            patience=self.cfg.train.lr_scheduler_patience,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"},
        }
