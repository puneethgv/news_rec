"""
dcn_v2.py — Deep Cross Network V2 (DCN-V2) for precision ranking.

Architecture (per the 2021 DCN V2 paper by Wang et al., still the most
cited production ranker design as of 2026):

  Input (824-dim):
    ╭─ user_emb        384-d  (mean-pooled MiniLM embeddings of history)
    ├─ candidate_emb   384-d  (MiniLM embedding of candidate article)
    ├─ category_emb     16-d  (nn.Embedding lookup)
    ├─ subcategory_emb  16-d  (nn.Embedding lookup)
    ├─ topic_emb        16-d  (LLM-extracted topic, nn.Embedding)
    ╰─ sentiment_emb     8-d  (LLM-extracted sentiment, nn.Embedding)

  Cross Network (3 layers):
    • Each layer: x_{l+1} = x_0 ⊙ (W_l · x_l + b_l) + x_l
    • W_l is a *full* weight matrix (not low-rank) — DCN-V2 "stacked" variant.
    • This explicitly models bounded-degree feature crosses.

  Deep Network (512 → 256 → 128):
    • Standard DNN with ReLU + dropout for implicit interactions.

  Combination:
    • concat(cross_out, deep_out) → Linear → Sigmoid → P(click).

~1.5M parameters — trains in minutes on a single GPU.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CrossLayer(nn.Module):
    """
    A single DCN-V2 cross layer with a full weight matrix.

    x_{l+1} = x_0 ⊙ (W · x_l + bias) + x_l
    """

    def __init__(self, dim: int) -> None:
        """
        Initializes the cross layer with a randomly initialized weight matrix and bias.

        Args:
            dim (int): The dimensionality of the input and output features.
        """
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x0: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
        """
        Computes the cross layer interaction.

        Args:
            x0 (torch.Tensor): The original input feature vector (B, dim).
            xl (torch.Tensor): The output of the preceding cross layer (B, dim).

        Returns:
            torch.Tensor: The crossed output (B, dim).
        """
        # x0, xl: (batch, dim)
        cross = x0 * (xl @ self.weight.T + self.bias)  # element-wise with x0
        return cross + xl


class CrossNetwork(nn.Module):
    """Stack of cross layers."""

    def __init__(self, dim: int, num_layers: int = 3) -> None:
        """
        Initializes the CrossNetwork.

        Args:
            dim (int): Dimensionality of the features.
            num_layers (int, optional): Number of stacked cross layers. Defaults to 3.
        """
        super().__init__()
        self.layers = nn.ModuleList([CrossLayer(dim) for _ in range(num_layers)])

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        """
        Passes the input through the sequence of cross layers.

        Args:
            x0 (torch.Tensor): Original un-crossed input features (B, dim).

        Returns:
            torch.Tensor: Fully crossed features (B, dim).
        """
        xl = x0
        for layer in self.layers:
            xl = layer(x0, xl)
        return xl


class DeepNetwork(nn.Module):
    """Standard MLP with ReLU + dropout."""

    def __init__(
        self,
        input_dim: int,
        layer_sizes: tuple[int, ...] = (512, 256, 128),
        dropout: float = 0.1,
    ) -> None:
        """
        Initializes the Deep MLP Network.

        Args:
            input_dim (int): Dimensionality of the initial input features.
            layer_sizes (tuple[int, ...], optional): A tuple of hidden layer sizes. Defaults to (512, 256, 128).
            dropout (float, optional): Dropout probability applied after each layer. Defaults to 0.1.
        """
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for size in layer_sizes:
            layers.extend(
                [
                    nn.Linear(prev, size),
                    nn.ReLU(inplace=True),
                    nn.BatchNorm1d(size),
                    nn.Dropout(dropout),
                ]
            )
            prev = size
        self.net = nn.Sequential(*layers)
        self.output_dim = layer_sizes[-1] if layer_sizes else input_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DCNv2Ranker(nn.Module):
    """
    Full DCN-V2 ranker.

    Takes user embedding, candidate embedding, and sparse category features,
    produces a click probability.
    """

    def __init__(
        self,
        user_emb_dim: int = 384,
        candidate_emb_dim: int = 384,
        category_vocab_size: int = 300,
        subcategory_vocab_size: int = 600,
        category_emb_dim: int = 16,
        subcategory_emb_dim: int = 16,
        topic_vocab_size: int = 500,
        sentiment_vocab_size: int = 4,
        topic_emb_dim: int = 16,
        sentiment_emb_dim: int = 8,
        num_cross_layers: int = 3,
        deep_layer_sizes: tuple[int, ...] = (512, 256, 128),
        dropout: float = 0.1,
    ) -> None:
        """
        Initializes the DCNv2 Ranker architecture combining the Cross and Deep networks.

        Instantiates embedding layers for sparse ID categories alongside linear
        layers to project feature concatenations.

        Args:
            user_emb_dim (int): Dimensionality of user vector.
            candidate_emb_dim (int): Dimensionality of candidate vector.
            category_vocab_size (int): Size of the category vocabulary.
            subcategory_vocab_size (int): Size of the subcategory vocabulary.
            ...
            dropout (float): Probability inside the Deep Network.
        """
        super().__init__()

        # ── sparse feature embeddings ──
        self.cat_embedding = nn.Embedding(
            category_vocab_size + 1,
            category_emb_dim,
            padding_idx=0,
        )
        self.subcat_embedding = nn.Embedding(
            subcategory_vocab_size + 1,
            subcategory_emb_dim,
            padding_idx=0,
        )
        # LLM-enriched feature embeddings
        self.topic_embedding = nn.Embedding(
            topic_vocab_size + 1,
            topic_emb_dim,
            padding_idx=0,
        )
        self.sentiment_embedding = nn.Embedding(
            sentiment_vocab_size + 1,
            sentiment_emb_dim,
            padding_idx=0,
        )

        # ── total input dimension ──
        self.input_dim = (
            user_emb_dim
            + candidate_emb_dim
            + category_emb_dim
            + subcategory_emb_dim
            + topic_emb_dim
            + sentiment_emb_dim
        )

        # ── cross & deep networks ──
        self.cross_net = CrossNetwork(self.input_dim, num_cross_layers)
        self.deep_net = DeepNetwork(self.input_dim, deep_layer_sizes, dropout)

        # ── combination → logit ──
        combined_dim = self.input_dim + self.deep_net.output_dim
        self.output_layer = nn.Sequential(
            nn.Linear(combined_dim, 1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        user_emb: torch.Tensor,
        candidate_emb: torch.Tensor,
        sparse_feats: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predicts the click probability given user, item, and sparse categorical features.

        Args:
            user_emb (torch.Tensor): Batched user history embeddings (B, 384).
            candidate_emb (torch.Tensor): Batched candidate article embeddings (B, 384).
            sparse_feats (torch.Tensor): Categorical features tensor containing
                indices for [cat, subcat, topic, sentiment] in shape (B, 4).

        Returns:
            torch.Tensor: The predicted click probability logit scores in shape (B,).
        """
        cat_emb = self.cat_embedding(sparse_feats[:, 0])  # (B, 16)
        subcat_emb = self.subcat_embedding(sparse_feats[:, 1])  # (B, 16)
        topic_emb = self.topic_embedding(sparse_feats[:, 2])  # (B, 16)
        sentiment_emb = self.sentiment_embedding(sparse_feats[:, 3])  # (B, 8)

        # Concatenate all features → (B, 824)
        x0 = torch.cat(
            [
                user_emb,
                candidate_emb,
                cat_emb,
                subcat_emb,
                topic_emb,
                sentiment_emb,
            ],
            dim=1,
        )

        # Cross + Deep (stacked architecture)
        cross_out = self.cross_net(x0)  # (B, 824)
        deep_out = self.deep_net(x0)  # (B, 128)

        # Combine → score
        combined = torch.cat([cross_out, deep_out], dim=1)  # (B, 952)
        return self.output_layer(combined).squeeze(1)  # (B,)
