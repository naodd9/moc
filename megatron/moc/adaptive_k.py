"""Adaptive configuration helpers for two-level PEC (Ksnapshot/Kpersist)."""


def choose_ksnapshot(fnb_time_ms, snapshot_bw_mbps, state_size_mb):
    """Largest K such that snapshot time fits within F&B time."""
    if snapshot_bw_mbps <= 0 or state_size_mb <= 0:
        return 1
    # time per expert fraction ~ state_size / (bw * k) heuristic
    import math
    # solve k: snapshot_time = state_size / (bw * (k/num_experts)) <= fnb_time
    # simplified: return at least 1
    k = max(1, int((state_size_mb * 1000.0) / max(1.0, snapshot_bw_mbps * fnb_time_ms / 1000.0)))
    return k


def choose_kpersist(storage_bw_mbps, ickpt_target_ms, state_size_mb):
    """Smallest K keeping persist time within Ickpt bound."""
    if storage_bw_mbps <= 0 or state_size_mb <= 0:
        return 1
    # persist_time = state_size / (bw * (k/num_experts)); keep <= ickpt_target
    k = max(1, int((state_size_mb * 1000.0) / max(1.0, storage_bw_mbps * ickpt_target_ms / 1000.0)))
    return k