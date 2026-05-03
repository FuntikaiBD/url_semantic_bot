from __future__ import annotations

import torch
from torch import nn


class CharCNNUrlClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 48,
        channels: int = 128,
        hidden_dim: int = 128,
        num_classes: int = 4,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)

        kernel_sizes = (3, 5, 7, 9)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(embed_dim, channels, kernel_size=kernel_size, padding=kernel_size // 2),
                    nn.BatchNorm1d(channels),
                    nn.GELU(),
                )
                for kernel_size in kernel_sizes
            ]
        )

        self.fc1 = nn.Linear(channels * len(kernel_sizes) * 2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x).transpose(1, 2)
        pooled = []

        for block in self.blocks:
            features = block(embedded)
            pooled.append(torch.max(features, dim=2).values)
            pooled.append(torch.mean(features, dim=2))

        merged = torch.cat(pooled, dim=1)
        merged = self.dropout(merged)
        merged = torch.relu(self.fc1(merged))
        merged = self.dropout(merged)
        return self.fc2(merged)
