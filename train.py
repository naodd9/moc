#!/usr/bin/env python
"""Megatron-DeepSpeed + MoC-System training entry point.

This script bridges the generic CLI emitted by ``run_training.sh`` to the
native Megatron argument names, prepares tokenizer/data inputs, writes a
runtime DeepSpeed config whose batch sizes match the launch, and then calls
``pretrain_gpt.pretrain``.

Supported launch examples are at the bottom of this file.
"""

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent


def _truthy(value) -> bool:
    if value is None:
        return False
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _has_arg(tokens, flag: str) -> bool:
    return any(tok == flag or tok.startswith(flag + "=") for tok in tokens)


def _add(argv, unknown, flag: str, value) -> None:
    if value is None:
        return
    if _has_arg(unknown, flag) or flag in argv:
        return
    argv.append(flag)
    argv.append(str(value))


def _add_flag(argv, unknown, flag: str) -> None:
    if _has_arg(unknown, flag) or flag in argv:
        return
    argv.append(flag)


def _as_expert_list(value):
    if value is None:
        return [1]
    if isinstance(value, int):
        return [value]
    return list(value)


def _preparse():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("-h", "--help", action="help",
                        help="show this bridge help and exit")

    # run_training.sh generic options
    parser.add_argument("--dataset", default="wikitext-103")
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument("--model", default="gpt-moe")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--moe-size", default="small")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--global-batch-size", type=int, default=None)
    parser.add_argument("--zero-stage", type=int, default=None)
    parser.add_argument("--seq-length", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--pp-size", type=int, default=1)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--ep-size", type=int, default=1)
    parser.add_argument("--num-experts", type=int, nargs="+", default=None)
    parser.add_argument("--moe-top-k", type=int, default=None)
    parser.add_argument("--moe-every-n", type=int, default=None)
    parser.add_argument("--aux-loss-weight", type=float, default=None)
    parser.add_argument("--capacity-factor", type=float, default=None)
    parser.add_argument("--n-embd", type=int, default=None)
    parser.add_argument("--n-inner", type=int, default=None)
    parser.add_argument("--n-head", type=int, default=None)
    parser.add_argument("--n-layer", type=int, default=None)
    parser.add_argument("--n-positions", type=int, default=None)
    parser.add_argument("--activation-function", default=None)
    parser.add_argument("--dense-ffn", type=int, default=None)
    parser.add_argument("--expert-ffn", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--max-dfs-keep", type=int, default=None)
    parser.add_argument("--base-freq", type=int, default=None)
    parser.add_argument("--diff-batch-freq", type=int, default=None)
    parser.add_argument("--steps-per-run", type=int, default=None)
    parser.add_argument("--exp-name", default=None)
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--compressor", default=None)
    parser.add_argument("--compress-ratio", type=float, default=None)
    parser.add_argument("--use-diff", action="store_true")
    parser.add_argument("--dfs-dir", default=None)
    parser.add_argument("--replay-metadata", action="store_true")
    parser.add_argument("--no-replay-metadata", action="store_true")

    # DeepSpeed / MoC native-ish options consumed for validation and forwarding
    parser.add_argument("--deepspeed", action="store_true")
    parser.add_argument("--deepspeed_config", default=None)

    parser.add_argument("--moc-enable", action="store_true")
    parser.add_argument("--moc-shard", action="store_true")
    parser.add_argument("--moc-pec-k", type=int, default=None)
    parser.add_argument("--moc-ksnapshot", type=int, default=None)
    parser.add_argument("--moc-kpersist", type=int, default=None)
    parser.add_argument("--moc-sharding-strategy", default=None)
    parser.add_argument("--moc-two-level", action="store_true")
    parser.add_argument("--moc-async", action="store_true")
    parser.add_argument("--moc-adaptive-k", action="store_true")
    parser.add_argument("--moc-selection", default=None)
    parser.add_argument("--moc-plt-threshold", type=float, default=None)
    parser.add_argument("--moc-layer-sizes", default=None)
    parser.add_argument("--moc-shm-root", default=None)
    parser.add_argument("--moc-node-id", default=None)
    parser.add_argument("--moc-failed-nodes", default=None)

    return parser.parse_known_args()


def _resolve_path(path):
    if path is None:
        return None
    path = os.path.expandvars(os.path.expanduser(str(path).strip()))
    if not path:
        return None
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = REPO_ROOT / candidate
    return candidate


def _find_data_prefix(dataset_path):
    """Resolve a Megatron ``*_text_document`` prefix from --dataset-path."""
    candidate = _resolve_path(dataset_path)
    if candidate is None:
        return None
    if candidate.is_file():
        if candidate.suffix in (".bin", ".idx"):
            prefix = candidate.with_suffix("")
            if Path(str(prefix) + ".bin").exists() and \
                    Path(str(prefix) + ".idx").exists():
                return str(prefix)
        return None
    if candidate.is_dir():
        patterns = ("*.bin", "*/*.bin", "*/*/*.bin")
        for pattern in patterns:
            for bin_path in sorted(candidate.glob(pattern)):
                prefix = bin_path.with_suffix("")
                if Path(str(prefix) + ".idx").exists():
                    return str(prefix)
        return None
    # Treat the argument as a prefix, e.g. /data/pile_text_document.
    if Path(str(candidate) + ".bin").exists() and \
            Path(str(candidate) + ".idx").exists():
        return str(candidate)
    return None


def _synthetic_data(save_dir: Path, dataset: str, seq_length: int):
    """Build a small indexed dataset for smoke runs without external data.

    Only global rank 0 writes; the other ranks wait for the atomically
    published .bin/.idx pair. This keeps multi-GPU startup race-free.
    """
    import time
    import numpy as np
    import torch

    safe_name = "".join(
        c if c.isalnum() or c in "-_" else "_" for c in dataset)
    prefix = save_dir / "moc_synthetic_data" / (
        safe_name + "_mmap_text_document")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    bin_path = Path(str(prefix) + ".bin")
    idx_path = Path(str(prefix) + ".idx")

    def _ready():
        return (bin_path.exists() and idx_path.exists()
                and bin_path.stat().st_size > 0
                and idx_path.stat().st_size > 0)

    if _ready():
        return str(prefix)

    rank = int(os.environ.get(
        "RANK", os.environ.get("LOCAL_RANK", "0")))
    if rank != 0:
        deadline = time.time() + 300
        while time.time() < deadline:
            if _ready():
                return str(prefix)
            time.sleep(1)
        raise SystemExit(
            "Timed out waiting for rank 0 to build synthetic data at {}"
            .format(prefix))

    tmp_prefix = Path(str(prefix) + ".tmp")
    from megatron.data.indexed_dataset import MMapIndexedDatasetBuilder
    builder = MMapIndexedDatasetBuilder(str(tmp_prefix) + ".bin", dtype=np.int64)
    rng = np.random.default_rng(1234)
    num_docs = 2048
    for _ in range(num_docs):
        tokens = rng.integers(
            0, 50256, size=seq_length + 1, dtype=np.int64)
        builder.add_item(torch.from_numpy(tokens))
        builder.end_document()
    builder.finalize(str(tmp_prefix) + ".idx")
    os.replace(str(tmp_prefix) + ".bin", str(bin_path))
    os.replace(str(tmp_prefix) + ".idx", str(idx_path))
    return str(prefix)


def _default_tokenizer(model_path):
    model_dir = _resolve_path(model_path)
    if model_dir is not None and model_dir.is_dir():
        vocab = model_dir / "vocab.json"
        merges = model_dir / "merges.txt"
        if vocab.exists() and merges.exists():
            return str(vocab), str(merges)
    vocab = REPO_ROOT / "examples_deepspeed" / "rebase" / "gpt2-vocab.json"
    merges = REPO_ROOT / "examples_deepspeed" / "rebase" / "gpt2-merges.txt"
    return str(vocab), str(merges)


def _config_is_legacy_zero2(path, config) -> bool:
    """Return True for the explicitly deprecated ZeRO-2 fallback config."""
    name = os.path.basename(str(path or "")).lower()
    marker = str(config.get("_moc_status", "")).lower()
    return name == "ds_config_moc_zero2.json" or marker in (
        "deprecated", "legacy", "fallback")


def _zero2_deprecation_message(path) -> str:
    return (
        "WARNING: {!r} is a deprecated ZeRO-2 fallback config. "
        "Use ds_config_moc_zero3.json for the migrated pipeline; "
        "MoE + ZeRO-3 is the primary path.".format(str(path))
    )


def _prepare_ds_config(original_path, save_dir, micro_batch, grad_accum,
                       global_batch, lr, moc_enable, stage_override=None):
    original = _resolve_path(original_path)
    if original is None or not original.is_file():
        raise SystemExit(
            "DeepSpeed config not found: {!r}. Set paths.deepspeed_config "
            "in the run JSON or pass --deepspeed_config.".format(
                original_path))
    with open(original, "r", encoding="utf-8") as handle:
        config = json.load(handle)

    legacy_zero2 = _config_is_legacy_zero2(original, config)
    if legacy_zero2:
        # Warn without polluting the runtime DeepSpeed config with keys the
        # engine does not understand.
        print(_zero2_deprecation_message(original), file=sys.stderr)

    config["train_micro_batch_size_per_gpu"] = int(micro_batch)
    config["gradient_accumulation_steps"] = int(grad_accum)
    config["train_batch_size"] = int(global_batch)

    optimizer = config.get("optimizer")
    if isinstance(optimizer, dict):
        params = optimizer.setdefault("params", {})
        if lr is not None:
            params["lr"] = float(lr)

    stage = int(config.get("zero_optimization", {}).get("stage", 0))
    if stage_override is not None:
        stage = int(stage_override)
        config.setdefault("zero_optimization", {})["stage"] = stage
    if moc_enable and stage < 2:
        raise SystemExit(
            "MoC sharded/async checkpointing requires ZeRO-2 or ZeRO-3. "
            "Set zero_optimization.stage to 2 or 3 in the DeepSpeed config.")
    if stage >= 3:
        # ZeRO-3 parameter partitioning: MoC snapshots the rank-local
        # ds_tensor shards, so the engine must not gather 16-bit weights on
        # save (that would OOM rank 0). Provide sane stage-3 defaults.
        zero = config.setdefault("zero_optimization", {})
        zero.setdefault("stage3_prefetch_bucket_size", 5e7)
        zero.setdefault("stage3_param_persistence_threshold", 1e5)
        zero["stage3_gather_16bit_weights_on_model_save"] = False
        zero.setdefault("overlap_comm", True)
        zero.setdefault("contiguous_gradients", True)

    runtime = save_dir / "ds_config_runtime.json"
    runtime.parent.mkdir(parents=True, exist_ok=True)
    tmp = runtime.with_name(
        runtime.name + ".{}.tmp".format(os.getpid()))
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    os.replace(tmp, runtime)
    return str(runtime), config, stage


def _build_native_args(args, unknown, ds_config, ds_stage, data_prefix,
                       vocab_file, merge_file, save_dir, runtime_config,
                       micro_batch, grad_accum, global_batch):
    native = []
    train_iters = args.steps_per_run or 149
    if args.steps_per_run is None and args.epochs:
        train_iters *= max(1, int(args.epochs))

    # Engine / precision / ZeRO.
    if args.deepspeed:
        native.append("--deepspeed")
    native.extend(["--deepspeed_config", runtime_config])
    _add(native, unknown, "--micro-batch-size", micro_batch)
    _add(native, unknown, "--global-batch-size", global_batch)
    _add(native, unknown, "--zero-stage", ds_stage)
    if _truthy(ds_config.get("bf16", {}).get("enabled")):
        _add_flag(native, unknown, "--bf16")
    elif _truthy(ds_config.get("fp16", {}).get("enabled")):
        _add_flag(native, unknown, "--fp16")

    # Model architecture.
    _add(native, unknown, "--hidden-size", args.n_embd)
    _add(native, unknown, "--num-attention-heads", args.n_head)
    _add(native, unknown, "--num-layers", args.n_layer)
    _add(native, unknown, "--max-position-embeddings",
         args.n_positions or args.seq_length)
    num_experts = _as_expert_list(args.num_experts)
    native.extend(["--num-experts"] + [str(x) for x in num_experts])
    _add(native, unknown, "--seq-length", args.seq_length or 256)

    ffn = args.n_inner
    if ffn is None:
        ffn = args.expert_ffn if max(num_experts) > 1 else args.dense_ffn
    _add(native, unknown, "--ffn-hidden-size", ffn)

    _add(native, unknown, "--pipeline-model-parallel-size", args.pp_size)
    _add(native, unknown, "--tensor-model-parallel-size", args.tp_size)
    if ds_stage >= 3:
        # DeepSpeed ZeRO-3 is incompatible with the pipeline engine. Force the
        # non-pipeline GPTModel path (MoE + EP already requires it).
        _add_flag(native, unknown, "--no-pipeline-parallel")
    if max(num_experts) > 1:
        _add(native, unknown, "--moe-expert-parallel-size", args.ep_size)
        _add_flag(native, unknown, "--create-moe-param-group")
        # DeepSpeed's MoE path (including ep_size == 1 and the ZeRO-2
        # fallback) must use GPTModel, not GPTModelPipe.  The pipeline engine
        # does not support DeepSpeed MoE/ZeRO combinations consistently.
        _add_flag(native, unknown, "--no-pipeline-parallel")
        _add(native, unknown, "--topk", args.moe_top_k or 1)
        _add(native, unknown, "--expert-interval", args.moe_every_n or 2)
        _add(native, unknown, "--moe-loss-coeff",
             args.aux_loss_weight if args.aux_loss_weight is not None else 0.01)
        if args.capacity_factor is not None:
            _add(native, unknown, "--moe-train-capacity-factor",
                 args.capacity_factor)
            _add(native, unknown, "--moe-eval-capacity-factor",
                 args.capacity_factor)

    activation = (args.activation_function or "gelu").lower()
    if activation in ("silu", "swiglu", "gated-silu"):
        _add_flag(native, unknown, "--swiglu")
    elif activation in ("squared-relu", "relu2", "squared_relu"):
        _add_flag(native, unknown, "--squared-relu")
    elif activation not in ("gelu", "geglu"):
        print("[train.py] warning: unsupported activation {!r}; using gelu"
              .format(activation), file=sys.stderr)

    # Data / tokenizer.
    _add(native, unknown, "--tokenizer-type", "GPT2BPETokenizer")
    _add(native, unknown, "--vocab-file", vocab_file)
    _add(native, unknown, "--merge-file", merge_file)
    if data_prefix is not None:
        _add(native, unknown, "--data-path", data_prefix)
    _add(native, unknown, "--data-impl", "mmap")
    _add(native, unknown, "--split", "969,30,1")

    # Optimizer / schedule.
    lr = args.lr
    if lr is None:
        lr = ds_config.get("optimizer", {}).get("params", {}).get("lr", 5e-4)
    _add(native, unknown, "--lr", lr)
    _add(native, unknown, "--min-lr", float(lr) * 0.1)
    _add(native, unknown, "--lr-decay-style", "cosine")
    _add(native, unknown, "--lr-decay-iters", train_iters)
    _add(native, unknown, "--lr-warmup-fraction", 0.01)
    _add(native, unknown, "--clip-grad", 1.0)
    params = ds_config.get("optimizer", {}).get("params", {})
    _add(native, unknown, "--weight-decay", params.get("weight_decay", 0.01))
    _add(native, unknown, "--adam-beta1", params.get("betas", [0.9, 0.999])[0])
    _add(native, unknown, "--adam-beta2", params.get("betas", [0.9, 0.999])[1])
    _add(native, unknown, "--adam-eps", params.get("eps", 1e-8))
    _add_flag(native, unknown, "--override-opt_param-scheduler")

    # Iteration / checkpoint behavior.
    _add(native, unknown, "--train-iters", train_iters)
    _add(native, unknown, "--save", str(save_dir))
    _add(native, unknown, "--save-interval",
         args.base_freq if args.base_freq and args.base_freq > 0 else train_iters)
    _add(native, unknown, "--log-interval", 1)
    _add(native, unknown, "--eval-interval", train_iters + 1)
    _add(native, unknown, "--eval-iters", 0)

    resume = args.resume_from
    if resume not in (None, "", "0", "None"):
        resume_path = _resolve_path(resume)
        if resume_path is not None and resume_path.exists():
            _add(native, unknown, "--load", str(resume_path))
        else:
            _add(native, unknown, "--load", str(save_dir))
    elif _has_arg(unknown, "--load") is False:
        model_path = _resolve_path(args.model_path)
        if model_path is not None and model_path.is_dir() and \
                (model_path / "latest_checkpointed_iteration.txt").exists():
            _add(native, unknown, "--load", str(model_path))

    # MoC-System.
    moc_enable = args.moc_enable or _truthy(os.environ.get("MOC_ENABLE"))
    if moc_enable:
        native.append("--moc-enable")
        strategy = args.moc_sharding_strategy or \
            os.environ.get("MOC_SHARDING_STRATEGY")
        if args.moc_shard:
            native.append("--moc-shard")
        elif strategy:
            native.extend(["--moc-sharding-strategy", strategy])
        else:
            native.extend(["--moc-sharding-strategy", "ee_an"])

        ksnapshot = args.moc_ksnapshot
        if ksnapshot is None and os.environ.get("MOC_K_SNAPSHOT"):
            ksnapshot = int(os.environ["MOC_K_SNAPSHOT"])
        kpersist = args.moc_kpersist
        if kpersist is None and os.environ.get("MOC_K_PERSIST"):
            kpersist = int(os.environ["MOC_K_PERSIST"])
        _add(native, unknown, "--moc-ksnapshot", ksnapshot)
        _add(native, unknown, "--moc-kpersist", kpersist)
        _add(native, unknown, "--moc-pec-k", args.moc_pec_k)

        two_level = args.moc_two_level or _truthy(os.environ.get("MOC_TWO_LEVEL"))
        async_mode = args.moc_async or _truthy(os.environ.get("MOC_ASYNC"))
        if async_mode:
            two_level = True
        if two_level:
            native.append("--moc-two-level")
        if async_mode:
            native.append("--moc-async")
        if args.moc_adaptive_k or _truthy(os.environ.get("MOC_ADAPTIVE_K")):
            native.append("--moc-adaptive-k")

        selection = args.moc_selection or os.environ.get("MOC_SELECTION")
        if selection:
            native.extend(["--moc-selection", selection])
        threshold = args.moc_plt_threshold
        if threshold is None and os.environ.get("MOC_PLT_THRESHOLD"):
            threshold = float(os.environ["MOC_PLT_THRESHOLD"])
        _add(native, unknown, "--moc-plt-threshold", threshold)
        _add(native, unknown, "--moc-layer-sizes", args.moc_layer_sizes)

        shm_root = args.moc_shm_root or os.environ.get("MOC_SHM_ROOT")
        if not shm_root and os.path.isdir("/dev/shm"):
            exp = args.exp_name or "moc_run"
            shm_root = "/dev/shm/moc_{}".format(
                "".join(c if c.isalnum() or c in "-_" else "_"
                        for c in exp))
        if shm_root:
            os.environ["MOC_SHM_ROOT"] = shm_root
        if args.moc_node_id:
            os.environ["MOC_NODE_ID"] = args.moc_node_id
        if args.moc_failed_nodes:
            os.environ["MOC_FAILED_NODES"] = args.moc_failed_nodes

    native.extend(unknown)
    return native


def main():
    args, unknown = _preparse()
    exp_name = args.exp_name or "moc_run"
    save_dir = _resolve_path(args.save_dir) or (
        REPO_ROOT / "checkpoints" / exp_name)
    save_dir.mkdir(parents=True, exist_ok=True)

    if args.use_diff or args.dfs_dir:
        print("[train.py] warning: flashdiff options are accepted but not "
              "used by Megatron-DeepSpeed", file=sys.stderr)

    seq_length = args.seq_length or 256
    world_size = int(os.environ.get(
        "WORLD_SIZE", os.environ.get("LOCAL_WORLD_SIZE", "1")))
    data_parallel = max(
        1, world_size // max(1, args.tp_size * args.pp_size))
    max_experts = max(_as_expert_list(args.num_experts))
    if max_experts > 1:
        if args.pp_size > 1:
            raise SystemExit(
                "DeepSpeed MoE + MoC currently requires --pp-size 1.")
        if args.ep_size > max_experts:
            raise SystemExit(
                "--ep-size cannot exceed the expert count.")
        if args.ep_size > 1 and data_parallel % args.ep_size != 0:
            raise SystemExit(
                "--ep-size must divide the data-parallel world size "
                "({} GPUs / tp {} / pp {}).".format(
                    world_size, args.tp_size, args.pp_size))

    original_ds_config = args.deepspeed_config or os.environ.get(
        "DEEPSPEED_CONFIG") or str(
            REPO_ROOT / "ds_config_moc_zero3.json")
    original_path = _resolve_path(original_ds_config)
    if original_path is None or not original_path.is_file():
        raise SystemExit(
            "DeepSpeed config not found: {!r}".format(original_ds_config))
    with open(original_path, "r", encoding="utf-8") as handle:
        ds_config = json.load(handle)

    micro_batch = args.micro_batch_size or args.batch_size
    if micro_batch is None:
        micro_batch = ds_config.get("train_micro_batch_size_per_gpu", 1)
    grad_accum = args.gradient_accumulation_steps
    if grad_accum is None:
        grad_accum = ds_config.get("gradient_accumulation_steps", 1)
    if args.global_batch_size is not None:
        global_batch = int(args.global_batch_size)
        if args.gradient_accumulation_steps is None:
            grad_accum = max(
                1, global_batch // (int(micro_batch) * data_parallel))
        if global_batch % (int(micro_batch) * data_parallel) != 0:
            raise SystemExit(
                "--global-batch-size must be divisible by "
                "micro-batch-size * data-parallel size ({} * {}).".format(
                    micro_batch, data_parallel))
    else:
        global_batch = int(micro_batch) * int(grad_accum) * data_parallel

    moc_enable = args.moc_enable or _truthy(os.environ.get("MOC_ENABLE"))
    runtime_config, ds_config, ds_stage = _prepare_ds_config(
        original_ds_config, save_dir, micro_batch, grad_accum,
        global_batch, args.lr, moc_enable,
        stage_override=args.zero_stage)
    if ds_stage >= 3 and int(args.pp_size) > 1:
        raise SystemExit(
            "DeepSpeed ZeRO-3 is incompatible with pipeline parallelism; "
            "set --pp-size 1.")
    expert_mode = "none"
    if max_experts > 1:
        if ds_stage >= 3:
            expert_mode = "EDP" if args.ep_size > 1 else "DP (ep_size=1)"
        else:
            expert_mode = "none (non-ZeRO3)"
    if os.environ.get("RANK", "0") == "0":
        print(
            "[MoC-Runtime] Effective ZeRO Stage: {} | Expert Partitioning: "
            "{} | world_size={} | dp_size={} | ep_size={} | tp_size={} | "
            "pp_size={} | pipeline_engine={}".format(
                ds_stage, expert_mode, world_size, data_parallel,
                args.ep_size, args.tp_size, args.pp_size,
                "disabled" if max_experts > 1 else "auto"),
            flush=True)
    if ds_stage >= 3 and max_experts > 1:
        from megatron.moc.zero3 import deepspeed_moe_stage3_supported
        if not deepspeed_moe_stage3_supported():
            raise RuntimeError(
                "MoE with ZeRO-3 is not available for this model layout. "
                "Installed DeepSpeed %s lacks AutoEP "
                "(deepspeed.module_inject.auto_ep_layer.AutoEPMoELayer) and "
                "its engine rejects the native DeepSpeed MoE path with "
                "'MoE not supported with Stage 3'. Install DeepSpeed >= 0.20.3 "
                "and migrate Megatron's MoE blocks to AutoEP, or use "
                "ds_config_moc_zero2.json / ZeRO-2. MOC_STRICT_ZERO3=%s; "
                "MoC will not silently downgrade the requested stage."
                % (getattr(__import__("deepspeed"), "__version__", "unknown"),
                   os.environ.get("MOC_STRICT_ZERO3", "0")))

    data_prefix = None
    if _has_arg(unknown, "--data-path") is False:
        data_prefix = _find_data_prefix(args.dataset_path)
        if data_prefix is None:
            if args.dataset_path:
                raise SystemExit(
                    "Could not find a Megatron .bin/.idx pair under "
                    "--dataset-path {!r}".format(args.dataset_path))
            data_prefix = _synthetic_data(
                save_dir, args.dataset, seq_length)
            if os.environ.get("RANK", "0") == "0":
                print("[train.py] warning: no --dataset-path; using synthetic "
                      "tokens at {}".format(data_prefix), file=sys.stderr)

    default_vocab, default_merge = _default_tokenizer(args.model_path)
    vocab_file = None if _has_arg(unknown, "--vocab-file") else default_vocab
    merge_file = None if _has_arg(unknown, "--merge-file") else default_merge
    for label, path in (("vocab", vocab_file), ("merges", merge_file)):
        if path is not None and not Path(path).exists():
            raise SystemExit(
                "Missing {} tokenizer file: {}".format(label, path))

    native = _build_native_args(
        args, unknown, ds_config, ds_stage, data_prefix,
        vocab_file, merge_file, save_dir, runtime_config,
        micro_batch, grad_accum, global_batch)

    if os.environ.get("RANK", "0") == "0":
        print("[train.py] exp={} model={} dataset={} data={}".format(
            exp_name, args.model, args.dataset, data_prefix))
        print("[train.py] micro_batch={} grad_accum={} global_batch={} "
              "world_size={} dp={}".format(
                  micro_batch, grad_accum, global_batch, world_size,
                  data_parallel))
        print("[train.py] deepspeed_config={} moc={} async={} shm_root={}"
              .format(runtime_config, moc_enable,
                      _truthy(os.environ.get("MOC_ASYNC")),
                      os.environ.get("MOC_SHM_ROOT", "")))

    sys.argv = [sys.argv[0]] + native

    # Import after argv is finalized; pretrain_gpt imports DeepSpeed.
    from megatron.core.enums import ModelType
    from pretrain_gpt import (
        data_post_process,
        forward_step as _pretrain_forward_step,
        model_provider,
        pretrain,
        train_valid_test_datasets_provider,
    )

    def _telemetry_loss_wrapper(loss_fn):
        import math
        from megatron.moc.telemetry import get_telemetry

        def _wrapped(output_tensor):
            loss, loss_dict = loss_fn(output_tensor)
            try:
                lm_loss = loss_dict.get('lm loss')
                if lm_loss is not None:
                    get_telemetry().record(
                        'acc', math.exp(-float(lm_loss)))
            except Exception:
                pass
            return loss, loss_dict

        return _wrapped

    def forward_step(data_iterator, model):
        output_tensor, loss_fn = _pretrain_forward_step(data_iterator, model)
        return output_tensor, _telemetry_loss_wrapper(loss_fn)

    pretrain(
        train_valid_test_datasets_provider,
        model_provider,
        ModelType.encoder_or_decoder,
        forward_step,
        args_defaults={"tokenizer_type": "GPT2BPETokenizer"},
        data_post_process=data_post_process,
    )


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# Example launches
# ---------------------------------------------------------------------------
# 1) Synthetic smoke run through the runner (4 GPUs, EP=2, async MoC):
#      ./run_training.sh --profile gpt-moe_small
#
# 2) Real data through the runner:
#      ./run_training.sh config_moc_4gpu.json
#    where paths.dataset_path points to a Megatron .bin/.idx prefix such as
#    /data/wikitext103_text_document.
#
# 3) Restart after node failures (healthy nodes are not listed):
#      MOC_FAILED_NODES="node-7,node-12" MOC_NODE_ID="$(hostname)" \
#          ./run_training.sh config_moc_4gpu.json
#
# 4) Direct deepspeed launch:
#      deepspeed --include localhost:0,1,2,3 --master_port 29501 train.py \
#        --dataset wikitext-103 \
#        --dataset-path /data/wikitext103_text_document \
#        --model gpt-moe --num-experts 8 --n-embd 256 --n-inner 512 \
#        --n-head 4 --n-layer 6 --n-positions 512 \
#        --seq-length 256 --batch-size 1 --gradient-accumulation-steps 1 \
#        --steps-per-run 200 --base-freq 50 --ep-size 2 \
#        --save-dir /shared/checkpoints/moe_small_moc \
#        --deepspeed --deepspeed_config ./ds_config_moc_zero3.json \
#        --moc-enable --moc-ksnapshot 1 --moc-kpersist 1 \
#        --moc-sharding-strategy ee_an --moc-two-level --moc-async
