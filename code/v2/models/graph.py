"""Graph helpers for HG-STGN.

The county graph is fixed for every day, so it is stored once as an edge list
(src -> dst, both directions for an undirected adjacency map). Aggregations work
on tensors shaped [B, N, d] (B days, N counties) with index_add_ along dim 1, so a
whole batch of day-graphs is processed without building a block-diagonal matrix.

No torch_geometric dependency on purpose: it keeps the Delta env simple and the
math visible for the report.
"""
from __future__ import annotations

import torch


def make_undirected(edge_index: torch.Tensor) -> torch.Tensor:
    """Return edges in both directions, without duplicates or self loops."""
    src, dst = edge_index
    both = torch.cat([torch.stack([src, dst]), torch.stack([dst, src])], dim=1)
    both = both[:, both[0] != both[1]]
    both = torch.unique(both, dim=1)
    return both


def in_degree(edge_index: torch.Tensor, n_nodes: int) -> torch.Tensor:
    """Number of incoming edges per node (float, at least 1 to avoid division by zero)."""
    deg = torch.zeros(n_nodes, dtype=torch.float32, device=edge_index.device)
    deg.index_add_(0, edge_index[1], torch.ones(edge_index.shape[1], device=edge_index.device))
    return deg.clamp(min=1.0)


def neighbor_mean(z: torch.Tensor, edge_index: torch.Tensor, deg: torch.Tensor) -> torch.Tensor:
    """Mean of neighbor features for every node.

    z: [B, N, d]; edge_index: [2, E] long (src, dst); deg: [N] in-degree (>= 1).
    Returns [B, N, d] where row i is the average of z[:, j] over edges j -> i.
    Nodes with no neighbors get zeros.
    """
    src, dst = edge_index
    out = torch.zeros_like(z)
    out.index_add_(1, dst, z[:, src, :])
    return out / deg.view(1, -1, 1)


def edge_softmax(scores: torch.Tensor, dst: torch.Tensor, n_nodes: int) -> torch.Tensor:
    """Softmax of edge scores over the incoming edges of each destination node.

    scores: [B, E]; dst: [E]. Returns [B, E] weights that sum to 1 per (batch, dst).
    """
    b = scores.shape[0]
    idx = dst.view(1, -1).expand(b, -1)
    smax = torch.full((b, n_nodes), float("-inf"), device=scores.device, dtype=scores.dtype)
    smax = smax.scatter_reduce(1, idx, scores, reduce="amax", include_self=True)
    ex = torch.exp(scores - smax.gather(1, idx))
    denom = torch.zeros((b, n_nodes), device=scores.device, dtype=scores.dtype)
    denom.index_add_(1, dst, ex)
    return ex / denom.gather(1, idx).clamp(min=1e-12)


def grid_graph(rows: int, cols: int) -> torch.Tensor:
    """4-neighbour grid graph (used by tests and the synthetic demo)."""
    ids = torch.arange(rows * cols).view(rows, cols)
    right = torch.stack([ids[:, :-1].reshape(-1), ids[:, 1:].reshape(-1)])
    down = torch.stack([ids[:-1, :].reshape(-1), ids[1:, :].reshape(-1)])
    return make_undirected(torch.cat([right, down], dim=1))
