# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.

from deepspeed.accelerator import get_accelerator
if get_accelerator().device_name() == 'cuda':
    try:
        from apex.optimizers import FusedAdam as _ApexFusedAdam
        from apex.optimizers import FusedSGD as SGD
        import torch
        _p = torch.nn.Parameter(torch.zeros(1, device='cuda'))
        try:
            _ApexFusedAdam([_p], lr=1e-3)
            Adam = _ApexFusedAdam
        except RuntimeError:
            from torch.optim import Adam
            from torch.optim import SGD
    except Exception:
        from torch.optim import Adam
        from torch.optim import SGD
else:
    from torch.optim import Adam
    from torch.optim import SGD

from megatron import get_args
from megatron.moc.zero3 import param_full_numel, param_full_shape

from .distrib_optimizer import DistributedOptimizer
from .grad_scaler import ConstantGradScaler, DynamicGradScaler
from .optimizer import Float16OptimizerWithFloat16Params, FP32Optimizer


def get_param_groups(modules,
                     no_weight_decay_cond,
                     scale_lr_cond,
                     lr_mult):
    """creates param groups based on weight decay condition (regularized vs non regularized)
       and learning rate scale condition (args.lr vs lr_mult * args.lr)
       scale_lr_cond is used during finetuning where head of the network requires a scaled
       version of the base learning rate. 
    """
    wd_no_scale_lr = []
    wd_scale_lr = []
    no_wd_no_scale_lr = []
    no_wd_scale_lr = []
    for module in modules:
        for name, param in module.named_parameters():
            if not param.requires_grad:
                continue

            if no_weight_decay_cond is not None:
                no_wd = no_weight_decay_cond(name, param)
            else:
                # do not regularize biases nor Norm parameters
                no_wd = name.endswith(".bias") or len(param_full_shape(param)) == 1

            if scale_lr_cond is not None:
                scale_lr = scale_lr_cond(name, param)
            else:
                scale_lr = False

            if not no_wd and not scale_lr:
                wd_no_scale_lr.append(param)
            elif not no_wd and scale_lr:
                wd_scale_lr.append(param)
            elif no_wd and not scale_lr:
                no_wd_no_scale_lr.append(param)
            else:
                no_wd_scale_lr.append(param)

    param_groups = []
    if len(wd_no_scale_lr):
        param_groups.append({'name': 'wd_no_scale_lr', 'params': wd_no_scale_lr, 'wd_mult': 1.0, 'lr_mult': 1.0})
    if len(wd_scale_lr):
        param_groups.append({'name': 'wd_scale_lr', 'params': wd_scale_lr, 'wd_mult': 1.0, 'lr_mult': lr_mult})
    if len(no_wd_no_scale_lr):
        param_groups.append({'name': 'no_wd_no_scale_lr', 'params': no_wd_no_scale_lr, 'wd_mult': 0.0, 'lr_mult': 1.0})
    if len(no_wd_scale_lr):
        param_groups.append({'name': 'no_wd_scale_lr', 'params': no_wd_scale_lr, 'wd_mult': 0.0, 'lr_mult': lr_mult})

    return param_groups

def split_moe_param_groups_for_optimizer(param_groups, max_group_size=178956971):
    """Split MoE params into expert groups using full ZeRO-3 sizes.

    DeepSpeed's stock splitter accumulates ``param.numel()``.  Under ZeRO-3 a
    partitioned parameter reports the placeholder size (zero), so all experts
    collapse into one group.  This variant uses ``param_full_numel`` while
    preserving the ``allreduce`` / ``group_name`` tags set on the experts.
    """
    from deepspeed.moe.utils import is_moe_param

    group_names = set()
    for param_group in param_groups:
        for param in param_group['params']:
            if is_moe_param(param):
                group_names.add(getattr(param, 'group_name', 'moe_expert'))
    if not group_names:
        return param_groups

    grouped = {}
    pg_names = []
    for index, param_group in enumerate(param_groups):
        pg_name = param_group.get('name') or 'group_{}'.format(index)
        pg_names.append(pg_name)
        grouped[pg_name] = {}
        for group_name in group_names:
            grouped[pg_name][group_name] = {
                **param_group, 'name': group_name, 'moe': True, 'params': []}

    for pg_name, param_group in zip(pg_names, param_groups):
        new_params = []
        for param in param_group['params']:
            if is_moe_param(param):
                group_name = getattr(param, 'group_name', 'moe_expert')
                grouped[pg_name][group_name]['params'].append(param)
            else:
                new_params.append(param)
        param_group['params'] = new_params

    for subgroups in grouped.values():
        for subgroup in subgroups.values():
            params = subgroup['params']
            if not params:
                continue
            if not max_group_size:
                param_groups.append(subgroup)
                continue
            current = []
            current_size = 0
            for param in params:
                size = param_full_numel(param)
                if current and current_size + size > max_group_size:
                    param_groups.append({**subgroup, 'params': current})
                    current = []
                    current_size = 0
                current.append(param)
                current_size += size
            if current:
                param_groups.append({**subgroup, 'params': current})
    return param_groups


def get_megatron_optimizer(model,
                           no_weight_decay_cond=None,
                           scale_lr_cond=None,
                           lr_mult=1.0):
    args = get_args()

    # Base optimizer.
    param_groups = get_param_groups(model,
                                    no_weight_decay_cond,
                                    scale_lr_cond,
                                    lr_mult)
    if args.create_moe_param_group:
        param_groups = split_moe_param_groups_for_optimizer(param_groups)

    if args.cpu_optimizer:
        assert args.optimizer == 'adam', 'CPU offloading is for Adam'
        if args.cpu_torch_adam:
            cpu_adam_optimizer = torch.optim.AdamW
        else:
            from deepspeed.ops.adam import DeepSpeedCPUAdam
            cpu_adam_optimizer = DeepSpeedCPUAdam
        optimizer = cpu_adam_optimizer(param_groups,
                                       lr=args.lr,
                                       weight_decay=args.weight_decay,
                                       betas=(args.adam_beta1, args.adam_beta2),
                                       eps=args.adam_eps,
                                       fp32_optimizer_states=not getattr(args, 'fp16_optimizer_states', False))
    else:
        if args.optimizer == 'adam':
            if args.ds_fused_adam:
                global Adam
                from deepspeed.ops.adam import FusedAdam
                Adam = FusedAdam
            optimizer = Adam(param_groups,
                            lr=args.lr,
                            weight_decay=args.weight_decay,
                            betas=(args.adam_beta1, args.adam_beta2),
                            eps=args.adam_eps)
        elif args.optimizer == 'sgd':
            optimizer = SGD(param_groups,
                            lr=args.lr,
                            weight_decay=args.weight_decay,
                            momentum=args.sgd_momentum)
        else:
            raise Exception('{} optimizer is not supported.'.format(
            args.optimizer))

    if args.deepspeed:
        return optimizer

    # Determine whether the params have main-grad field.
    params_have_main_grad = False
    if args.use_contiguous_buffers_in_local_ddp:
        params_have_main_grad = True

    # Mixed precision optimizer.
    # - Note: both the Float16Optimizer and the DistributedOptimizer inherit
    #   from the MixedPrecisionOptimizer, which manages any optimizer where
    #   the model params and main params are distinct.
    if args.fp16 or args.bf16 or args.use_distributed_optimizer:

        # Grad scaler:
        #    if loss-scale is provided, instantiate the constant scaler.
        #    if we are using fp16 and loss-scale is not present, use a
        #       dynamic scaler.
        #    otherwise we are running in bf16 with no loss-scale so
        #       leave it as None.
        grad_scaler = None

        # Constant loss scale.
        if args.loss_scale:
            grad_scaler = ConstantGradScaler(args.loss_scale)

        # Dynamic loss scale.
        else:
            if args.fp16:
                grad_scaler = DynamicGradScaler(
                    initial_scale=args.initial_loss_scale,
                    min_scale=args.min_loss_scale,
                    growth_factor=2.0,
                    backoff_factor=0.5,
                    growth_interval=args.loss_scale_window,
                    hysteresis=args.hysteresis)

        # Megatron optimizer.
        opt_ty = DistributedOptimizer \
            if args.use_distributed_optimizer else \
            Float16OptimizerWithFloat16Params
        return opt_ty(optimizer,
                      args.clip_grad,
                      args.log_num_zeros_in_grad,
                      params_have_main_grad,
                      args.use_contiguous_buffers_in_local_ddp,
                      args.fp16,
                      args.bf16,
                      args.params_dtype,
                      grad_scaler,
                      model)

    # FP32.
    return FP32Optimizer(optimizer, args.clip_grad,
                         args.log_num_zeros_in_grad,
                         params_have_main_grad,
                         args.use_contiguous_buffers_in_local_ddp,
                         model)
