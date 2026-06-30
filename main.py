# Commandline/config loading at the top, global cfg
import os
from omegaconf import OmegaConf
import hydra

config = None
@hydra.main(config_path="config", config_name="main", version_base=None)
def get_config(conf: OmegaConf):
    global config
    config = conf
get_config()
os.environ["HUGGINGFACE_HUB_CACHE"] = config.hf_cache_dir
os.environ["HF_HOME"] = config.hf_cache_dir

from typing import Tuple

import torch
import lightning.pytorch as pl
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.trainer import Trainer
from lightning.pytorch.utilities import rank_zero_only

from models import resolve_target_model, compute_vanilla_hidden_dim
from data import load_dataset, GraphDataModule, GraphPromptDataModule
from utils import set_strategy, get_extra_features_dim
from trainer import TrainerModule
from layers import resolve_target_backbone

torch.set_float32_matmul_precision('high')
torch.multiprocessing.set_sharing_strategy("file_system")


def setup_trainer(cfg: OmegaConf, logger, model_name: str) -> Tuple[Trainer, ModelCheckpoint]:
    """
    Set up PyTorch Lightning trainer with checkpointing and device configuration.

    Args:
        cfg (OmegaConf): Hydra configuration object.
        logger: PyTorch Lightning logger instance.

    Returns:
        Tuple[Trainer, ModelCheckpoint]: The configured PyTorch Lightning trainer and checkpoint callback.
    """
    
    # Mode selection
    if cfg.train.score_key in ["rocauc", "ap", "acc"]:
        mode = "max"
    elif cfg.train.score_key in ["rmse", "mae", "mse"]:
        mode = "min"
    else:
        raise ValueError(f"Unknown score key for checkpoint mode selection: {cfg.train.score_key}")
    
    # Maintain checkpoint based on validation score
    checkpoint_callback = ModelCheckpoint(
        monitor="val_score",
        mode=mode,
        save_top_k=1,
        save_last=cfg.train.save_last,
        dirpath=cfg.train.checkpoints_path,
        filename=f"{model_name}-" + "epoch={epoch}-val_score={val_score:.4f}",
    )

    devices = torch.cuda.device_count() if torch.cuda.is_available() else 1
    trainer = Trainer(
        max_epochs=cfg.train.epochs,
        logger=logger,
        callbacks=[checkpoint_callback],
        devices=1 if cfg.debug else devices,
        strategy=set_strategy(cfg),
        default_root_dir=cfg.train.logs_path,
        log_every_n_steps=10,
    )

    return trainer, checkpoint_callback

def evaluate_best_model(trainer, checkpoint_callback, model, graph_dataset, cfg, dm):
    """
    Evaluate the best model checkpoint on the test dataset.

    This function loads the best model from the checkpoint specified by the 
    `checkpoint_callback`, restores it with the provided model architecture, 
    dataset, and configuration, and evaluates it using the given test dataloader.
    The evaluation runs only on rank zero (main process in distributed settings).

    Args:
        trainer (pl.Trainer): PyTorch Lightning trainer used for testing.
        checkpoint_callback (pl.callbacks.ModelCheckpoint): Callback containing the 
            path to the best saved model checkpoint.
        model (pl.LightningModule): The model architecture to restore from checkpoint.
        graph_dataset (Dataset): The graph dataset used for evaluation.
        cfg (dict or Namespace): Configuration object containing model/training parameters.
        dm (pl.LightningDataModule): DataModule providing the test dataloader.

    Returns:
        None
            Prints the path of the best model and outputs test results through the trainer.
    """
    best_model_path = checkpoint_callback.best_model_path
    best_model = TrainerModule.load_from_checkpoint(
        best_model_path,
        model=model,
        graph_dataset=graph_dataset,
        cfg=cfg,
    )
    trainer.validate(best_model, dataloaders=dm.val_dataloader())
    trainer.test(best_model, dataloaders=dm.test_dataloader())
    print(f"Best model path: {best_model_path}")


def main(cfg: OmegaConf):
    """
    Train and evaluate a model on an OGB dataset.

    This function sets up:
    - Environment variables
    - Dataset loading
    - PyTorch Lightning Trainer
    - Model training and testing

    Args:
        cfg (OmegaConf): Hydra configuration object.
    """
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # Set random seed for reproducibility
    if cfg.seed != 0 or cfg.debug:
        pl.seed_everything(cfg.seed, workers=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)

    # data loading
    graph_dataset = load_dataset(
        cfg.dataset,
        cfg.datasets_path,
        add_virtual_node=cfg.graph_level,
        **cfg.data,
    )

    # Support different data modules
    if cfg.eval_vanilla or cfg.variant == "node-level":
        dm = GraphDataModule(graph_dataset, batch_size=cfg.train.batch_size, graph_level=cfg.graph_level, num_steps=cfg.train.num_steps)
    elif cfg.variant == "message-level":
        dm = GraphPromptDataModule(cfg, graph_dataset)
    dm.prepare_data()

    # Target model setup
    model_cls = resolve_target_model(cfg.variant)
    backbone_cls = resolve_target_backbone(cfg.model.backbone, False)

    # For binary classification (num_classes=2), use num_tasks output channels
    # For multi-class classification (num_classes>2), use num_classes * num_tasks
    if graph_dataset.num_classes == 2:
        out_channels = graph_dataset.num_tasks
    else:
        out_channels = graph_dataset.num_classes * graph_dataset.num_tasks
        
    # If using embedding, the input means the number of classes to embed
    if cfg.model.embed_node_features == 'embedding':
        input_node_features = cfg.data.num_node_classes
    else:
        input_node_features = graph_dataset.num_features
    

    data_arguments = dict(
        input_node_features_channels=input_node_features,
        out_channels=out_channels,
        extra_features_channels=get_extra_features_dim(cfg),
    )
    
    # Handle edge features original dimensionality, if relevant
    if cfg.model.embed_edge_features is not None and cfg.model.embed_edge_features != "none":
        data_arguments["input_edge_features_channels"] = graph_dataset.num_edge_features

    # avoid meaningless configuration of node features
    if cfg.model.embed_node_features is None or cfg.model.embed_node_features == "none":
        cfg.model.node_features_channels = graph_dataset.num_features
        
    kwargs = dict(conv_cls=backbone_cls, **data_arguments, **cfg.model)
    model = model_cls(**kwargs)

    if cfg.eval_vanilla:

        print("Evaluating Vanilla GCN...")
        model_cls = resolve_target_model("vanilla")
        backbone_cls = resolve_target_backbone(cfg.model.backbone, True)
        hidden_dim = compute_vanilla_hidden_dim(model,
                                                cfg.model.backbone,
                                                cfg.model.node_features_channels,
                                                cfg.model.num_layers)
        kwargs = dict(conv_cls=backbone_cls, **data_arguments, **cfg.model)
        kwargs.update(hidden_channels=hidden_dim, conv_name=cfg.model.backbone)

        model = model_cls(**kwargs)

    # Count trainable parameters
    trainable_params = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad)
    config = OmegaConf.to_container(cfg, resolve=True)
    config["model"]["parameter_count"] = trainable_params

    # Set up wandb logging or don't log
    if cfg.wandb.enabled:
        logger = WandbLogger(
            project=cfg.wandb.project,
            name=cfg.wandb.name,
            entity=cfg.wandb.entity,
            log_model=False,
            config=config,
        )
    else:
        logger = None

    # Setup trainer
    trainer, checkpoint_callback = setup_trainer(
        cfg, logger, cfg.variant if not cfg.eval_vanilla else "vanilla")

    trainer_module = TrainerModule(
        model=model,
        graph_dataset=graph_dataset,
        cfg=cfg,
    )

    # train the model
    trainer.fit(trainer_module, datamodule=dm)

    # Load and test the best model
    evaluate_best_model(trainer, checkpoint_callback, model, graph_dataset, cfg, dm)

if __name__ == "__main__":
    main(cfg=config)
