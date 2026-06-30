import math
import numpy as np
import torch
import torch.nn as tnn
import torch.nn.functional as F
import torch_geometric as pyg
import torch_geometric.nn as pyg_nn
from torch_geometric.nn.models import MLP, GCN
from torch_geometric.data import Data
from torch_geometric.utils import to_dense_batch

from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder

from typing import Callable, Optional, Literal, Tuple
import inspect


def resolve_target_model(model_name: str) -> type:
    """
    Resolve and return the appropriate model class based on the given model name.
    This function maps string identifiers to their corresponding GCN model classes,
    providing a convenient way to instantiate models dynamically based on configuration
    or user input.
    Args:
        model_name (str): The name of the model to resolve. Case-insensitive matching is performed.
    Returns:
        type: The corresponding model class that can be instantiated.
    Raises:
        ValueError: If the provided model_name is not recognized or supported.
    """

    model_name = model_name.lower()

    if model_name == "vanilla":
        return VanillaGCN
    elif model_name == "node-level":
        return EnrichedGCN
    elif model_name == "message-level":
        return MCAMPNN
    else:
        raise ValueError(f"Unknown model name: {model_name}")


def resolve_node_embedding(
    embed_node_features, embedding_dim: int, original_dim: int = None
) -> tnn.Module:
    """
    Resolve the node embedding method based on the provided string identifier.
    This method creates and returns the appropriate node embedding module based on the
    specified embedding type. It supports molecular embeddings using AtomEncoder,
    linear transformations, index-based embedding via torch.nn.Embedding, and identity (no embedding).
    Args:
        embed_node_features (str): The type of node embedding to use. Must be one of:
            - 'molecular': Uses AtomEncoder for molecular graph embeddings
            - 'linear': Uses a linear transformation layer
            - 'embedding': Uses index-based embedding (torch.nn.Embedding). `original_dim` is
               interpreted as the number of embeddings (num_embeddings) and is required.
            - 'none': Uses identity mapping (no transformation)
        embedding_dim (int): The output dimension of the embedding layer.
        original_dim (int, optional): The input dimension for linear embedding.
            For 'linear', this is the input feature dimension. For 'embedding', this is
            the number of embeddings (num_embeddings). Required when node_embedding is
            'linear' or 'embedding'. Defaults to None.
    Returns:
        tnn.Module: The configured embedding module ready for use in the model.
    Raises:
        ValueError: If node_embedding is not one of the supported options.
        ValueError: If original_dim is not provided when node_embedding is 'linear'.
    """

    if embed_node_features == "molecular":
        return AtomEncoder(emb_dim=embedding_dim)
    elif embed_node_features == "linear":
        if original_dim is None:
            raise ValueError(
                "original_dim must be provided when node_embedding is 'linear'."
            )

        return pyg_nn.Linear(original_dim, embedding_dim)

    elif embed_node_features == "embedding":
        # original_dim is interpreted as num_embeddings for nn.Embedding
        if original_dim is None:
            raise ValueError(
                "original_dim must be provided when node_embedding is 'embedding' (num_embeddings)."
            )

        return tnn.Embedding(num_embeddings=original_dim, embedding_dim=embedding_dim)

    elif embed_node_features is None or embed_node_features == "none":
        return tnn.Identity()
    else:
        raise ValueError(
            f"Invalid embed_node_features: {embed_node_features}. Choose from ['molecular', 'linear', 'embedding', 'none']."
        )


def resolve_edge_embedding(
        embed_edge_features, embedding_dim: int, original_dim: int = None
    ) -> tnn.Module:
        """
        Resolve the edge embedding method based on the provided string identifier.
        Mirrors `resolve_node_embedding` but for edge features. Supported options:
            - 'molecular': Uses AtomEncoder (if applicable) with emb_dim=embedding_dim
            - 'linear': Uses a linear projection from original_dim -> embedding_dim
            - 'embedding': Uses nn.Embedding with num_embeddings=original_dim
            - 'none' or None: Identity mapping
        """

        if embed_edge_features == "molecular":
            return BondEncoder(emb_dim=embedding_dim)
        elif embed_edge_features == "linear":
            if original_dim is None:
                raise ValueError(
                    "original_dim must be provided when edge_embedding is 'linear'."
                )

            return pyg_nn.Linear(original_dim, embedding_dim)

        elif embed_edge_features == "embedding":
            if original_dim is None:
                raise ValueError(
                    "original_dim must be provided when edge_embedding is 'embedding' (num_embeddings)."
                )

            return tnn.Embedding(num_embeddings=original_dim, embedding_dim=embedding_dim)

        elif embed_edge_features is None or embed_edge_features == "none":
            return tnn.Identity()
        else:
            raise ValueError(
                f"Invalid embed_edge_features: {embed_edge_features}. Choose from ['molecular', 'linear', 'embedding', 'none']."
            )


def compute_vanilla_hidden_dim(
    target_model: tnn.Module,
    backbone: str,
    in_channels: int,
    num_layers: int
) -> int:
    """
    Compute the hidden dimension for a vanilla GNN model based on target model parameters.
    This function calculates the hidden dimension by solving a quadratic equation that relates
    the number of parameters in different GNN architectures to the hidden dimension size.
    Args:
        target_model (tnn.Module): The target model whose parameter count will be matched.
        backbone (str): The GNN backbone architecture.
        in_channels (int): Number of input features/channels.
        num_layers (int): Number of layers in the network. Must be >= 2.
    Returns:
        int: The computed hidden dimension, guaranteed to be at least 1.
    Raises:
        ValueError: If num_layers < 2.
        NotImplementedError: If num_layers == 2 (linear equation case not implemented).
    Note:
        The function sets up and solves a quadratic equation of the form ah² + bh + c = 0
        where h is the hidden dimension and the coefficients depend on the backbone type.
    """
    

    # Calculate the number of trainable parameters in the target model
    target_params = sum(math.prod(p.size()) for p in target_model.parameters() if p.requires_grad)
    
    if num_layers < 2:
        raise ValueError("Expecting at least two layers")

    if num_layers == 2:
        raise NotImplementedError("num_layers=2 leads to linear equation, which is not implemented yet.")
    
    if backbone == "gcn":
        a = num_layers - 1  # Coefficient of h^2
        b = in_channels + num_layers  # Coefficient of h
        c = -target_params  # Constant term
        
    elif backbone in ["graphsage", "graphconv"]:
        a = 2 * (num_layers - 1)  # Coefficient of h^2
        b = 2 * in_channels + num_layers  # Coefficient of h
        c = -target_params  # Constant term
        
    elif backbone == "gat":
        a = num_layers - 1  # Coefficient of h^2
        b = 3 * num_layers + in_channels  # Coefficient of h
        c = -target_params  # Constant term
        
    elif backbone == "gatv2":
        a = num_layers - 1  # Coefficient of h^2
        b = num_layers + in_channels  # Coefficient of h
        c = -target_params / 2  # Constant term (divided by 2 due to attention mechanism)

    elif backbone in ["gin", "gine"]:
        a = 2 * num_layers - 1  # Coefficient of h^2
        b = in_channels + 2 * num_layers  # Coefficient of h
        c = - target_params  # Constant term
        
    elif backbone == "gps":
        a = 10 * num_layers  # Coefficient of h^2
        b = 13 * num_layers  # Coefficient of h
        c = - target_params  # Constant term
        
    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    h = np.roots([a, b, c])
    # Take the positive root
    h = [root for root in h if root.real > 0 and abs(root.imag) < 1e-10]
    if h:
        h = h[0].real
    else:
        # If no positive real root, use linear approximation
        h = -c / b
    return max(1, int(round(h)))


class EnrichedGCN(tnn.Module):
    """
    A Graph Convolutional Network (GCN) model enriched with extra features using multiple fusion strategies.
    The EnrichedGCN class integrates node features with additional features (e.g., text embeddings) using one of three strategies: concatenation, summation, or attention. The model projects both node and extra features through MLPs, applies cross-attention, and fuses the results before passing them through a GCN for node classification or representation learning.
    """

    STRATEGIES = ["concat", "sum", "attn"]
    EMBED_NODE_FEATURES_OPTIONS = ["molecular", "mlp", "none"]

    def __init__(
        self,
        node_features_channels: int,
        extra_features_channels: int,
        out_channels: int,
        hidden_channels: int,
        num_layers: int = 2,
        attn_heads: int = 8,
        gcn_dropout: float = 0.0,
        attn_dropout: float = 0.0,
        embed_node_features: Literal["molecular", "linear", "none"] = "molecular",
        input_node_features_channels: Optional[int] = None,
        mlp_layers: Optional[int] = 2,
        mlp_dropout: Optional[float] = 0.3,
        strategy: Literal["concat", "sum", "attn"] = "concat",
        attn_dim: Optional[int] = None,
        *args, **kwargs
    ):
        super(EnrichedGCN, self).__init__()
        
        # Set default attn_dim if not provided
        if attn_dim is None:
            attn_dim = hidden_channels // attn_heads
        
        # select node feature embedding method
        if embed_node_features == "molecular":
            if strategy == "sum":
                emb_dim = attn_dim * attn_heads
            else:
                emb_dim = node_features_channels
            self.embed_node_features = AtomEncoder(emb_dim=emb_dim)
        elif embed_node_features == "none":
            self.embed_node_features = tnn.Identity()
            if strategy == "sum":
                print(
                    "Warning: Using 'none' for node feature embedding with 'sum' strategy may lead to dimension mismatch. Ensure that the input dimensions are compatible."
                )
        elif embed_node_features == "linear":
            if input_node_features_channels is None:
                raise ValueError(
                    "input_node_features_channels must be provided when node_embedding is 'linear'."
                )
            self.embed_node_features = MLP(
                in_channels=input_node_features_channels,
                out_channels=node_features_channels,
                num_layers=1,
            )
        else:
            raise ValueError(
                f"Invalid embed_node_features: {embed_node_features}. "
                f"Choose from {self.EMBED_NODE_FEATURES_OPTIONS}."
            )
            
        # select strategy
        if strategy == "concat":
            in_channels = node_features_channels + attn_dim * attn_heads
            self.forward = self.forward_concat
        elif strategy == "sum":
            in_channels = attn_dim * attn_heads
            self.forward = self.forward_sum
            self.projection_embedding_to_attn = MLP(
                in_channels=node_features_channels,
                out_channels=in_channels,
                num_layers=1,
            )
        elif strategy == "attn":
            in_channels = attn_dim * attn_heads
            self.forward = self.forward_attn
        else:
            raise ValueError(
                f"Invalid strategy: {strategy}. Choose from {self.STRATEGIES}."
            )
        self.strategy = strategy

        self.gcn = GCN(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            dropout=gcn_dropout,
        )

        self.mlp_extra_features = MLP(
            in_channels=extra_features_channels,
            hidden_channels=extra_features_channels,
            out_channels=attn_dim * attn_heads,
            num_layers=mlp_layers,
            dropout=mlp_dropout,
        )
        self.mlp_node_features = MLP(
            in_channels=node_features_channels,
            hidden_channels=node_features_channels,
            out_channels=attn_dim * attn_heads,
            num_layers=mlp_layers,
            dropout=mlp_dropout,
        )

        self.cross_attention = tnn.MultiheadAttention(
            embed_dim=attn_dim * attn_heads,
            num_heads=attn_heads,
            dropout=attn_dropout,
        )

    def _attend(
        self, node_features: torch.Tensor, extra_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Attend to text embeddings using node features.

        Args:
            node_features (torch.Tensor): Node features of shape [num_nodes, in_channels].
            extra_features (torch.Tensor): Text embeddings of shape [seq_length, extra_features_dim].

        Returns:
            torch.Tensor: Attention output.
        """

        # Process node features and extra features through MLPs
        prj_node_features = self.mlp_node_features(node_features)
        prj_extra_features = self.mlp_extra_features(extra_features)

        attn, _ = self.cross_attention(
            prj_node_features, prj_extra_features, prj_extra_features
        )
        return attn

    def forward_concat(
        self,
        graph: pyg.data.Data,
        extra_features: torch.Tensor,
    ) -> torch.Tensor:

        node_features = self.embed_node_features(graph.x)
        # print(f"rate of nan in embedded node_features: {torch.isnan(node_features).sum().item() / node_features.numel()}")

        attn = self._attend(node_features, extra_features)
        x = torch.cat([node_features, attn], dim=-1)
        x = self.gcn(x, graph.edge_index)

        return x

    def forward_sum(
        self,
        graph: pyg.data.Data,
        extra_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass of the GCN model with text enrichment using summation strategy.

        Args:
            graph (torch_geometric.data.Data): Graph data containing node features and edge index.
            extra_features (torch.Tensor): Text embeddings of shape [seq_length, extra_features_dim].

        Returns:
            torch.Tensor: Output node representations after GCN layers.
        """

        node_features = self.embed_node_features(graph.x)

        attn = self._attend(node_features, extra_features)

        node_features = self.projection_embedding_to_attn(node_features)
        x = node_features + attn
        x = self.gcn(x, graph.edge_index)

        return x

    def forward_attn(
        self,
        graph: pyg.data.Data,
        extra_features: torch.Tensor,
        graph_level: bool
    ) -> torch.Tensor:
        """
        Forward pass of the GCN model with text enrichment using attention strategy.

        Args:
            graph (torch_geometric.data.Data): Graph data containing node features and edge index.
            extra_features (torch.Tensor): Text embeddings of shape [seq_length, extra_features_dim].

        Returns:
            torch.Tensor: Output node representations after GCN layers.
        """

        node_features = self.embed_node_features(graph.x)

        attn = self._attend(node_features, extra_features)

        x = attn
        x = self.gcn(x, graph.edge_index)

        return x


class VanillaGCN(tnn.Module):
    """
    A simple GCN model for node classification.

    Args:
        in_channels (int): Number of input features per node.
        hidden_channels (int): Number of hidden channels in the GCN layers.
        out_channels (int): Number of output channels (e.g., number of classes).
        num_layers (int): Number of GCN layers.
        dropout (float): Dropout rate for the GCN layers.
    """

    def __init__(
        self,
        conv_cls: pyg_nn.MessagePassing,
        node_features_channels,
        hidden_channels,
        out_channels,
        num_layers=2,
        dropout=0.0,
        normalization=None,
        conv_name="",
        embed_node_features: Literal["molecular", "linear", "none"] = "molecular",
        input_node_features_channels: Optional[int] = None,
        # Edge feature support
        edge_features_channels: int = 0,
        embed_edge_features: Literal["molecular", "linear", "embedding", "none"] = None,
        input_edge_features_channels: Optional[int] = None,
        *args,
        **kwargs
    ):
        super(VanillaGCN, self).__init__()

        # Build GCN layers manually
        self.layers = tnn.ModuleList()
        self.dropout = tnn.Dropout(dropout)
        
        # Check if this is GPSConv which needs input projection for different dimensions
        is_gps_conv = conv_name == "gps"
        
        # Add input projection if GPSConv and dimensions don't match, it's a horriblely implemented layer who forces input and output dims to be the same
        if is_gps_conv and node_features_channels != hidden_channels:
            self.input_proj = pyg_nn.Linear(node_features_channels, hidden_channels)
            first_layer_in_channels = hidden_channels
        else:
            self.input_proj = None
            first_layer_in_channels = node_features_channels
        
        # Check if conv supports edge_dim parameter
        conv_signature = inspect.signature(conv_cls.__init__)
        conv_supports_edge_features = 'edge_dim' in conv_signature.parameters
        
        # Edge feature handling similar to MCAMPNN
        self._has_edge_features = edge_features_channels > 0 and conv_supports_edge_features
        
        if self._has_edge_features:
            self.embed_edges = resolve_edge_embedding(
                embed_edge_features,
                edge_features_channels,
                input_edge_features_channels,
            )
            edge_dim = edge_features_channels
        else:
            self.embed_edges = lambda **kwargs: None
            edge_dim = None

        # First layer
        if self._has_edge_features:
            self.layers.append(conv_cls(in_channels=first_layer_in_channels, out_channels=hidden_channels, edge_dim=edge_dim))
        else:
            self.layers.append(conv_cls(in_channels=first_layer_in_channels, out_channels=hidden_channels))

        # Intermediate layers (all output to hidden_channels)
        for _ in range(num_layers - 1):
            if self._has_edge_features:
                self.layers.append(conv_cls(in_channels=hidden_channels, out_channels=hidden_channels, edge_dim=edge_dim))
            else:
                self.layers.append(conv_cls(in_channels=hidden_channels, out_channels=hidden_channels))

        # Project to output channels (following MessageCAGCN paradigm)
        self.final_prj = pyg_nn.Linear(
            in_channels=hidden_channels,
            out_channels=out_channels,
            bias=True,
        )

        self.embed_node_features = resolve_node_embedding(embed_node_features, 
                                                          node_features_channels,
                                                          input_node_features_channels)

    def forward(self, graph, *args, **kwargs):
        x = self.embed_node_features(graph.x)
        
        # Squeeze if node features are of shape [num_nodes, 1, features]
        if x.dim() == 3:
            x = x.squeeze(1)
        
        # Apply input projection if needed for GPSConv
        if self.input_proj is not None:
            x = self.input_proj(x)
        
        # Handle edge features if present
        if self._has_edge_features:
            edge_attr = graph.edge_attr if hasattr(graph, 'edge_attr') else None
            edge_attr = self.embed_edges(edge_attr).squeeze(1)

        else:
            edge_attr = None
        
        # Apply GCN layers with layer normalization and activation
        for layer in self.layers:
            args = (x, graph.edge_index) if edge_attr is None else (x, graph.edge_index, edge_attr)
            x = layer(*args)
            x = F.layer_norm(x, x.shape[-1:])
            x = F.relu(x)
            x = self.dropout(x)

        
        # Project to output channels (following MessageCAGCN paradigm)
        x = self.final_prj(x)
        
        return x


class MessageCAGCNLayer(pyg_nn.MessagePassing):
    """A message passing layer for Cross-Attention Graph Convolutional Networks (CAGCN).This version attends the messages before aggregation."""

    def __init__(
        self,
        in_channels: int,
        extra_features_channels: int,
        out_channels: int,
        num_heads: int,
        gcn_dropout: float = 0.0,
        attn_dropout: float = 0.0,
        aggr: str = "add",
    ):
        super().__init__(aggr=aggr)

        # following the original formulation for GCN
        self.prj_messages = pyg_nn.Linear(in_channels, out_channels, bias=False)
        self.bias = tnn.Parameter(torch.zeros(out_channels))

        self.prj_extra_features = pyg_nn.Linear(
            extra_features_channels, out_channels
        )

        if out_channels % num_heads != 0:
            raise ValueError(
                f"out_channels ({out_channels}) must be divisible by num_heads ({num_heads})."
            )

        self.mha = tnn.MultiheadAttention(
            embed_dim=out_channels,
            num_heads=num_heads,
            batch_first=True,
            dropout=attn_dropout,
        )
        self.attn_weight = tnn.Parameter(torch.tensor(0.1))

        self.gcn_dropout = tnn.Dropout(gcn_dropout)

        self.reset_parameters()

    def reset_parameters(self):
        self.prj_messages.reset_parameters()
        self.bias.data.fill_(0)
        self.prj_extra_features.reset_parameters()
        self.attn_weight.data.fill_(0.1)

        # Reset MultiheadAttention parameters
        for module in self.mha.modules():
            if isinstance(module, tnn.Linear):
                tnn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    tnn.init.zeros_(module.bias)

    def forward(self, graph: Data, extra_features: torch.Tensor, extra_mask: torch.Tensor):
        """
        Forward pass of the MessageCAGCNLayer.

        Args:
            x (torch.Tensor): Node features of shape [num_nodes, in_channels].
            edge_index (torch.Tensor): Edge indices of shape [2, num_edges].
            extra_features (torch.Tensor): Extra features of shape [L, extra_features_channels].
        """

        x = graph.x
        edge_index = graph.edge_index
        batch = graph.batch if hasattr(graph, 'batch') else None

        messages = self.gcn_dropout(self.prj_messages(x))

        # Compute normalization
        row, col = edge_index
        deg = pyg.utils.degree(col, x.size(0), dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        # Start propagating messages
        out = self.propagate(
            edge_index, x=messages, norm=norm, batch=batch, source_nodes=edge_index[0], extra_features=extra_features, extra_mask=extra_mask
        )

        # Apply a final bias vector
        out = out + self.bias

        return out

    def message(self, x_j, norm, batch, source_nodes, extra_features, extra_mask):
        """
        Message function for the CAGCN layer.

        Args:
            x_j (torch.Tensor): Messages from neighboring nodes, shape [num_edges, out_channels].
            norm (torch.Tensor): Normalization factors, shape [num_edges].
            extra_features (torch.Tensor): Extra features for attention, shape [B, L, extra_features_channels].

        Returns:
            torch.Tensor: Processed messages after attention.
        """

        x_j *= norm.view(-1, 1)  # GCN normalization

        _extra_features = self.gcn_dropout(
            self.prj_extra_features(extra_features)
        )

        messages_batch, messages_mask = to_dense_batch(x_j, batch[source_nodes])  # [num_graphs, max(num_edges), features], [num_graphs, max(num_edges)]

        # Use key_padding_mask to handle padding in extra_features (keys/values)
        # key_padding_mask should be True for positions that should be ignored
        key_padding_mask = ~extra_mask  # [B, S] - True for padded positions in extra_features

        attn_scores, _ = self.mha(
            query=messages_batch,
            key=_extra_features,
            value=_extra_features,
            key_padding_mask=key_padding_mask,  # Mask padded positions in keys/values
        )  # [B, max(num_edges), features]

        if attn_scores.isnan().any():
            raise ValueError("NaN detected in attention scores.")
        
        # Mask attention scores for padded message positions
        # This ensures that padded queries don't contribute any attention information
        attn_scores = attn_scores.masked_fill(~messages_mask.unsqueeze(-1), 0.0)
        
        # Undo the batching
        attn_scores = attn_scores[messages_mask]
        
        # Apply attention weight and add to original messages
        out = x_j + self.attn_weight * attn_scores
        
        return out


class MessageCAGCN(tnn.Module):

    def __init__(
        self,
        node_features_channels: int,
        extra_features_channels: int,
        out_channels: int,
        hidden_channels: int,
        num_layers: int,
        attn_heads: int,
        activation: Callable = F.relu,
        gcn_dropout: float = 0.0,
        attn_dropout: float = 0.0,
        embed_node_features: Literal["molecular", "linear", "none"] = "molecular",
        normalization: Literal["batch", "layer", "instance", "none"] = "none",
        input_node_features_channels: Optional[int] = None,
        *args,
        **kwargs
    ):

        super().__init__()

        self.embed_nodes = resolve_node_embedding(
            embed_node_features, node_features_channels, input_node_features_channels
        )

        self.layers = tnn.ModuleList()

        # First layer
        self.layers.append(
            MessageCAGCNLayer(
                in_channels=node_features_channels,
                extra_features_channels=extra_features_channels,
                out_channels=hidden_channels,
                num_heads=attn_heads,
                gcn_dropout=gcn_dropout,
                attn_dropout=attn_dropout,
            )
        )

        # Intermediate layers
        for _ in range(num_layers - 1):
            self.layers.append(
                MessageCAGCNLayer(
                    in_channels=hidden_channels,
                    extra_features_channels=extra_features_channels,
                    out_channels=hidden_channels,
                    num_heads=attn_heads,
                    gcn_dropout=gcn_dropout,
                    attn_dropout=attn_dropout,
                )
            )

        # project to output channels
        self.final_prj = pyg_nn.Linear(
            in_channels=hidden_channels,
            out_channels=out_channels,
            bias=True,
        )
        self.activation = activation

    def _resolve_normalization(
        self, normalization: str, num_features: int
    ) -> tnn.Module:
        """
        Resolve the normalization method based on the provided string.
        
        Args:
            normalization (str): Type of normalization ('batch', 'layer', 'instance', 'none').
            num_features (int): Number of features for the normalization layer.
            
        Returns:
            tnn.Module: The normalization layer.
        """
        if normalization == "batch":
            return tnn.BatchNorm1d(num_features)
        elif normalization == "layer":
            return tnn.LayerNorm(num_features)
        elif normalization == "instance":
            return tnn.InstanceNorm1d(num_features)
        elif normalization == "none":
            return tnn.Identity()
        else:
            raise ValueError(
                f"Invalid normalization: {normalization}. Choose from ['batch', 'layer', 'instance', 'none']."
            )

    def forward(self, graph: Data, extra_features: Tuple[torch.Tensor, torch.Tensor]):
        """
        Forward pass of the MessageCAGCN model.

        Args:
            graph (torch_geometric.data.Data): Graph data containing node features and edge index.
            extra_features (torch.Tensor): Extra features of shape [L, extra_features_channels].

        Returns:
            torch.Tensor: Output node representations after all layers.
        """
        # Unpack extra features
        extra_features, extra_mask = extra_features

        # Embed node features
        graph.x = self.embed_nodes(graph.x)

        # Normalize extra features
        extra_features = F.layer_norm(extra_features, extra_features.shape[-1:])

        for i, layer in enumerate(self.layers):
            x = layer(graph, extra_features, extra_mask)
            x = F.layer_norm(x, x.shape[-1:])
            x = self.activation(x)
            if x.isnan().any():
                raise ValueError(f"NaN detected in node features after layer {i}.")
            graph.x = x

        # Last layer without activation
        x = self.final_prj(x)

        return x


class MCAMPNN(tnn.Module):

    def __init__(
        self,
        conv_cls: type,
        node_features_channels: int,
        extra_features_channels: int,
        out_channels: int,
        hidden_channels: int,
        num_layers: int,
        attn_heads: int,
        edge_features_channels: int = 0,
        activation: Callable = F.relu,
        gcn_dropout: float = 0.0,
        attn_dropout: float = 0.0,
        learned_scaler: bool = True,
        scaler_init: float = 0.1,
        strategy: str = "attn",
        embed_node_features: Literal["molecular", "linear", "embedding", "none"] = "molecular",
        embed_edge_features: Literal["molecular", "linear", "embedding", "none"] = "molecular",
        normalization: Literal["batch", "layer", "instance", "none"] = "none",
        input_node_features_channels: Optional[int] = None,
        input_edge_features_channels: Optional[int] = None,
        *args,
        **kwargs,
    ):

        super().__init__()

        self.embed_nodes = resolve_node_embedding(
            embed_node_features,
            node_features_channels,
            input_node_features_channels,
        )

        self._has_edge_features = edge_features_channels > 0
        if self._has_edge_features:
            # Create an embedding module for edge features
            self.embed_edges = resolve_edge_embedding(
                embed_edge_features,
                edge_features_channels,
                input_edge_features_channels,
            )
            edge_dim = edge_features_channels
        else:
            self.embed_edges = lambda **kwargs: None  # No edge features, do nothing
            edge_dim = None

        self.layers = tnn.ModuleList()

        # First layer
        self.layers.append(
            conv_cls(
                in_channels=node_features_channels,
                out_channels=hidden_channels,
                mca_kv_dim=extra_features_channels,
                mca_num_heads=attn_heads,
                mca_dropout=attn_dropout,
                scaler_learned=learned_scaler,
                scaler_init=scaler_init,
                strategy=strategy,
                edge_dim=edge_dim,
            )
        )

        # Intermediate layers
        for _ in range(num_layers - 1):
            self.layers.append(
                conv_cls(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    mca_kv_dim=extra_features_channels,
                    mca_num_heads=attn_heads,
                    mca_dropout=attn_dropout,
                    scaler_learned=learned_scaler,
                    scaler_init=scaler_init,
                    strategy=strategy,
                    edge_dim=edge_dim,
                )
            )

        # project to output channels
        self.final_prj = pyg_nn.Linear(
            in_channels=hidden_channels,
            out_channels=out_channels,
            bias=True,
        )
        self.activation = activation

    def _resolve_normalization(
        self, normalization: str, num_features: int
    ) -> tnn.Module:
        """
        Resolve the normalization method based on the provided string.

        Args:
            normalization (str): Type of normalization ('batch', 'layer', 'instance', 'none').
            num_features (int): Number of features for the normalization layer.

        Returns:
            tnn.Module: The normalization layer.
        """
        if normalization == "batch":
            return tnn.BatchNorm1d(num_features)
        elif normalization == "layer":
            return tnn.LayerNorm(num_features)
        elif normalization == "instance":
            return tnn.InstanceNorm1d(num_features)
        elif normalization == "none":
            return tnn.Identity()
        else:
            raise ValueError(
                f"Invalid normalization: {normalization}. Choose from ['batch', 'layer', 'instance', 'none']."
            )

    def forward(
        self,
        graph: Data,
        extra_features: Tuple[torch.Tensor, torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass of the MCAMPNN model. This implementation disregards edge features.

        Args:
            graph (Data): Graph data containing node features and edge index.
            extra_features (Tuple[torch.Tensor, torch.Tensor]): Extra features and mask.

        Returns:
            Tensor: Output node representations.
        """
        # Unpack extra features
        extra_features, extra_mask = extra_features

        # Extract node features, edge indices, and batch information
        x = graph.x
        edge_index = graph.edge_index
            
        batch = getattr(graph, 'batch', None)
        
        # For graph level tasks, different graphs are batched together and 
        # identified by 'batch' attribute. If not present, assume all nodes 
        # belong to a single graph.
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        # Embed node features
        x = self.embed_nodes(x)

        # remove unneeded dimension added by nn.Embedding
        if x.dim() == 3:
            x = x.squeeze(1)  

        # Handle edge features if present
        if self._has_edge_features:
            edge_attr = graph.edge_attr if hasattr(graph, 'edge_attr') else None
            edge_attr = self.embed_edges(edge_attr).squeeze(1)  # remove unneeded dimension added by nn.Embedding
        else:
            edge_attr = None

        # Normalize extra features
        extra_features = F.layer_norm(extra_features, extra_features.shape[-1:])

        for layer in self.layers:
            x = layer(x, 
                      edge_index, 
                      graphs_batch=batch, 
                      edge_attr=edge_attr,
                      extra_kv=extra_features, 
                      extra_kv_mask=extra_mask)
            x = F.layer_norm(x, x.shape[-1:])
            x = self.activation(x)

        # Last layer without activation, update graph node representations
        x = self.final_prj(x)

        return x
