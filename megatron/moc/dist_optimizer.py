"""Helpers for Megatron's distributed optimizer parameter state.

Megatron's ``DistributedOptimizer`` stores its sharded fp32 parameter state
separately from the normal optimizer ``state_dict()``. These wrappers keep the
MoC sharded save/load path working when ``--use-distributed-optimizer`` is
enabled, with a fallback for implementations that expect a directory instead
of a file path.
"""

import os
from typing import Optional

DEFAULT_FILENAME = "distrib_optim.pt"


def save_parameter_state(optimizer, directory: Optional[str]) -> Optional[str]:
    """Save distributed parameter state into ``directory``.

    Returns the path used, or ``None`` when the optimizer does not support it.
    """
    if optimizer is None or not directory:
        return None
    if not hasattr(optimizer, "save_parameter_state"):
        return None
    try:
        os.makedirs(directory, exist_ok=True)
    except OSError:
        return None

    path = os.path.join(directory, DEFAULT_FILENAME)
    try:
        optimizer.save_parameter_state(path)
        return path
    except TypeError:
        # Some Megatron versions take the checkpoint directory.
        try:
            optimizer.save_parameter_state(directory)
            return directory
        except Exception:
            return None
    except Exception:
        return None


def load_parameter_state(optimizer, directory: Optional[str]) -> bool:
    """Load distributed parameter state from ``directory`` if present."""
    if optimizer is None or not directory:
        return False
    if not hasattr(optimizer, "load_parameter_state"):
        return False
    path = os.path.join(directory, DEFAULT_FILENAME)
    try:
        if os.path.exists(path):
            optimizer.load_parameter_state(path)
        else:
            optimizer.load_parameter_state(directory)
        return True
    except Exception:
        return False
