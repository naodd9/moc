"""Rank-aware expert selection helpers for MoC-System."""


def select_experts_for_rank(pec, rank, checkpoint_idx, num_moe_layers, num_layers=None):
    """Select experts per layer for a given rank."""
    if num_layers is None:
        num_layers = num_moe_layers or 1
    result = {}
    for layer in range(num_moe_layers):
        ep_rank = None
        if getattr(pec, "ep_size", 1) > 1:
            ep_rank = int(rank) % int(pec.ep_size)
        result[layer] = pec.select_experts(
            layer_idx=layer, checkpoint_idx=checkpoint_idx, rank=rank,
            num_layers=num_layers, ep_rank=ep_rank)
    return result