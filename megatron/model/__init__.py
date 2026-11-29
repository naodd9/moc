# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.

import torch
from deepspeed.accelerator.real_accelerator import get_accelerator

if get_accelerator().device_name() == 'xpu':
    import intel_extension_for_pytorch
if get_accelerator().device_name() == 'cuda':
    from .fused_layer_norm import MixedFusedLayerNorm as LayerNorm
    from apex.normalization import MixedFusedRMSNorm as RMSNorm
else:
    if hasattr(torch.xpu, "IpexRmsNorm"):
        from .fused_rmsnorm import RMSNorm
    else:
        from .rmsnorm import RMSNorm
    from .layernorm import SPLayerNorm as LayerNorm

from .distributed import DistributedDataParallel
try:
    from .bert_model import BertModel
except Exception:
    BertModel = None
from .gpt_model import GPTModel, GPTModelPipe
try:
    from .t5_model import T5Model
except Exception:
    T5Model = None
from .language_model import get_language_model
from .module import Float16Module
