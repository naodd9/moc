"""Rank-aware expert selection helpers for MoC-System."""


def select_experts_for_rank(pec, rank, checkpoint_idx, num_moe_layers, num_layers=None):
    """Select experts per layer for a given rank."""
    if num_layers is None:
        num_layers = num_moe_layers or 1
    result = {}
    for layer in range(num_moe_layers):
        result[layer] = pec.select_experts(
            layer_idx=layer, checkpoint_idx=checkpoint_idx, rank=rank,
            num_layers=num_layers)
    return result