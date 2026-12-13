"""Simulated ZeRO-3 save/recovery tests for MoC.

These tests do not require GPUs or a distributed launch.  They build a tiny
model whose parameters carry the same partition attributes DeepSpeed ZeRO-3
adds (``ds_tensor``/``ds_shape``/``ds_numel``/``ds_id``) and exercise the
rank-local snapshot, persist, and recovery paths.
"""

import copy
import multiprocessing as mp
import os
import tempfile
import traceback
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from megatron.moc.ds_checkpoint import load_moc_shard, reconstruct_model, save_moc_sharded
from megatron.moc.index import MoCIndex
from megatron.moc.integration import _persist_subset
from megatron.moc.optimizer_state import filter_optimizer_state_dict
from megatron.moc.parallel_state import MoCParallelState
from megatron.moc.param_index import ModelParamIndex
from megatron.moc.pec import (
    PartialExpertsCheckpointer,
    canonical_union_selection,
)
from megatron.moc.persist import write_persist
from megatron.moc.recovery import (
    MoCCheckpointFormatError,
    _load_storage_payload,
    _load_tmpfs_snapshot,
    load_two_level,
)
from megatron.moc.sharding import build_sharding_plan
from megatron.moc.snapshot import SnapshotEngine
from megatron.moc.zero3 import collect_local_shards, load_local_shards


class _Expert(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden))


class _FakeMoE(nn.Module):
    def __init__(self, hidden, num_experts, num_local_experts=None,
                 ep_rank=0, ep_size=1):
        super().__init__()
        self.num_experts = int(num_experts)
        self.num_local_experts = int(
            num_local_experts if num_local_experts is not None
            else num_experts)
        self.ep_rank = int(ep_rank)
        self.ep_size = int(ep_size)
        start = self.ep_rank * self.num_local_experts
        self.local_expert_indices = list(
            range(start, start + self.num_local_experts))
        self.gate = nn.Linear(hidden, self.num_experts)
        self.experts = nn.ModuleList(
            [_Expert(hidden) for _ in range(self.num_local_experts)])


class _Layer(nn.Module):
    def __init__(self, hidden, num_experts, num_local_experts=None,
                 ep_rank=0, ep_size=1):
        super().__init__()
        self.norm = nn.Parameter(torch.ones(hidden))
        self.mlp = _FakeMoE(
            hidden, num_experts, num_local_experts=num_local_experts,
            ep_rank=ep_rank, ep_size=ep_size)


class _FakeGPT(nn.Module):
    def __init__(self, hidden=8, num_experts=2, num_layers=1,
                 num_local_experts=None, ep_rank=0, ep_size=1):
        super().__init__()
        encoder = nn.Module()
        encoder.layers = nn.ModuleList(
            [_Layer(hidden, num_experts,
                    num_local_experts=num_local_experts,
                    ep_rank=ep_rank, ep_size=ep_size)
             for _ in range(num_layers)])
        self.language_model = nn.Module()
        self.language_model.encoder = encoder
        self.language_model.embedding = nn.Parameter(torch.randn(hidden))


def _make_zero3(model):
    """Mimic DeepSpeed ZeRO-3: partition into a single local ds_tensor."""
    originals = {}
    for idx, (_name, param) in enumerate(model.named_parameters()):
        full = param.detach().clone()
        originals[_name] = full.clone()
        param.ds_shape = torch.Size(full.shape)
        param.ds_numel = full.numel()
        param.ds_id = idx
        param.ds_process_group = None
        param.ds_tensor = full.reshape(-1).clone()
        param.ds_tensor.ds_numel = full.numel()
        # Partitioned parameters have an empty placeholder ``data``.
        param.data = torch.empty(0, dtype=full.dtype)
    return originals


def _make_pstate(**overrides):
    base = dict(
        dp_rank=0, dp_size=1, ep_rank=0, ep_size=1,
        tp_rank=0, tp_size=1, pp_rank=0, pp_size=1,
        global_rank=0, global_size=1,
    )
    base.update(overrides)
    return MoCParallelState(**base)


# ---------------------------------------------------------------------------
# Multi-rank CPU tests.  These use real torch.distributed/gloo collectives but
# replace the DeepSpeed engine/optimizer with local ``ds_tensor`` shards.  The
# installed DeepSpeed 0.16.4 rejects MoE + ZeRO-3 before the engine starts, so
# the gated end-to-end engine test lives in test_integration.py and is skipped
# with an explicit blocked reason.
# ---------------------------------------------------------------------------
def _distributed_model(rank, hidden=4, num_experts=4, ep_size=2):
    model = _FakeGPT(
        hidden=hidden, num_experts=num_experts,
        num_local_experts=num_experts // ep_size,
        ep_rank=rank, ep_size=ep_size,
    )
    local = num_experts // ep_size
    for name, param in model.named_parameters():
        if ".mlp.experts." in name:
            local_id = int(name.split(".mlp.experts.", 1)[1].split(".", 1)[0])
            global_id = rank * local + local_id
            param.data.fill_(100.0 + global_id)
        else:
            param.data.copy_(torch.arange(
                param.numel(), dtype=param.dtype).reshape(param.shape))
    return model


def _prepare_distributed_zero3(model, index, rank, world_size,
                               dp_group, edp_group):
    """Create rank-local non-expert chunks and complete local expert shards."""
    originals = {}
    for idx, (name, param) in enumerate(model.named_parameters()):
        full = param.detach().clone()
        originals[name] = full.clone()
        spec = index.specs.get(name)
        is_expert = bool(spec is not None and spec.is_expert)
        flat = full.reshape(-1)
        if is_expert:
            # Experts are replicated only inside their EDP group; with
            # ep_size == dp_size this rank is the sole replica (world size 1).
            shard = flat.clone()
            group = edp_group
        else:
            # Real ZeRO-3 partitions non-expert parameters across DP ranks.
            shard = flat[rank::world_size].clone()
            group = dp_group
        param.ds_shape = torch.Size(full.shape)
        param.ds_numel = full.numel()
        param.ds_id = 1000 * (rank + 1) + idx
        param.ds_process_group = group
        param.ds_tensor = shard
        param.ds_tensor.ds_numel = int(shard.numel())
        param.data = torch.empty(0, dtype=full.dtype)
    return originals


def _distributed_selection(rank, iteration):
    pec = PartialExpertsCheckpointer(
        k=1, strategy="sequential", num_experts=4, num_moe_layers=1,
        moe_layer_indices=[0], k_snapshot=1, k_persist=1,
        ep_rank=rank, ep_size=2)
    local = pec.select_for_all_layers(
        checkpoint_idx=iteration - 1, rank=rank, ep_rank=rank)
    canonical = canonical_union_selection(
        pec, checkpoint_idx=iteration - 1)
    return pec, local, canonical


def _distributed_metadata(pec, canonical, plan, iteration):
    metadata = pec.make_metadata(canonical, advance=False).to_dict()
    metadata.update({
        "iteration": int(iteration),
        "generation": int(iteration) - 1,
        "experts_per_layer": {"0": 4},
        "num_experts": 4,
        "moe_layer_indices": [0],
        "checkpointed_expert_ids": [list(canonical.get(0, []))],
        "snapshot_expert_ids": [list(canonical.get(0, []))],
        "sharding_strategy": "ee_an",
        "sharding_plan": plan.to_metadata(),
    })
    return metadata


def _write_distributed_persist(iteration, rank, save_dir, model, index,
                               pstate):
    pec, local, canonical = _distributed_selection(rank, iteration)
    plan = build_sharding_plan(
        index, pstate, canonical, strategy="ee_an")
    tensors, shards = collect_local_shards(
        model, local, index=index, pstate=pstate)
    buf = SimpleNamespace(
        iteration=iteration,
        tensors=tensors,
        zero3=True,
        zero3_shards=shards,
        persist_selection=local,
        snapshot_selection=local,
        k_persist=1,
        k_snapshot=1,
        optimizer_state={},
        client_state={"iteration": iteration},
        moc_metadata=_distributed_metadata(
            pec, canonical, plan, iteration),
    )
    write_persist(buf, plan, pstate, index, save_dir)
    return local, canonical, plan


def _bump_expert_shards(model, index, amount=10):
    for name, param in model.named_parameters():
        spec = index.specs.get(name)
        if spec is not None and spec.is_expert:
            param.ds_tensor.data.add_(float(amount))


def _distributed_worker(rank, world_size, init_file, save_dir, queue, mode):
    import torch.distributed as dist
    try:
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
        os.environ["MOC_NODE_ID"] = str(rank)
        os.environ["RANK"] = str(rank)
        os.environ["LOCAL_RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29599")
        dist.init_process_group(
            "gloo", init_method="file://{}".format(init_file),
            rank=rank, world_size=world_size)
        # GatheredParameters uses deepspeed.comm rather than torch.distributed
        # for its world-group identity check.  Register the already-initialized
        # torch backend with DeepSpeed without creating a second process group.
        try:
            import deepspeed
            deepspeed.init_distributed(
                dist_backend="gloo", dist_init_required=False)
            ds_comm = deepspeed.comm
            dp_group = ds_comm.new_group(list(range(world_size)))
            edp_group = ds_comm.new_group([rank])
        except Exception:
            dp_group = dist.group.WORLD
            edp_group = dist.new_group([rank])

        model = _distributed_model(rank)
        index = ModelParamIndex(model)
        pstate = _make_pstate(
            dp_rank=rank, dp_size=world_size, ep_rank=rank, ep_size=2,
            global_rank=rank, global_size=world_size)
        originals = _prepare_distributed_zero3(
            model, index, rank, world_size, dp_group, edp_group)
        local_ids = sorted({
            spec.expert_id for spec in index.specs.values()
            if spec.is_expert and spec.expert_id is not None
        })
        expected_local_ids = [rank * 2, rank * 2 + 1]
        if local_ids != expected_local_ids:
            raise AssertionError(
                "rank {} local expert ids {} != {}".format(
                    rank, local_ids, expected_local_ids))
        for layer, expert_id, _name in index.iter_expert_keys():
            if expert_id not in local_ids:
                raise AssertionError(
                    "index mixed non-local expert {} on rank {}".format(
                        expert_id, rank))

        if mode == "mapping":
            # Exercise DeepSpeed's GatheredParameters path without creating a
            # real engine: all_gather/partition are the two operations the
            # context invokes, and the EDP group here has size one so no
            # cross-EP weights can be introduced.
            expert_params = [
                (name, param) for name, param in model.named_parameters()
                if index.specs.get(name) is not None
                and index.specs[name].is_expert
            ]
            gather_ok = False
            try:
                from deepspeed.runtime.zero.partition_parameters import (
                    GatheredParameters,
                )
                name, param = expert_params[0]
                full_expected = originals[name].clone()

                def _all_gather(param_list=None):
                    param.data = param.ds_tensor.data.view(
                        param.ds_shape).clone()

                def _partition(param_list=None, has_been_updated=False):
                    param.data = torch.empty(
                        0, dtype=param.ds_tensor.dtype,
                        device=param.ds_tensor.device)

                param.all_gather = _all_gather
                param.partition = _partition
                with GatheredParameters(param, modifier_rank=0):
                    gathered = param.data.detach().clone()
                if not torch.equal(gathered, full_expected):
                    raise AssertionError(
                        "GatheredParameters changed rank {} expert {}"
                        .format(rank, index.specs[name].expert_id))
                if param.data.numel() != 0:
                    raise AssertionError(
                        "GatheredParameters did not repartition expert")
                gather_ok = True
            except ImportError:
                gather_ok = False

            # This is the save-side assertion: only this rank's complete local
            # expert tensor is collected.
            selection = {0: [local_ids[0]]}
            tensors, shards = collect_local_shards(
                model, selection, index=index, pstate=pstate)
            saved_ids = set()
            values = {}
            for name, _tensor in tensors.items():
                spec = index.specs.get(name)
                if spec is not None and spec.is_expert:
                    saved_ids.add(spec.expert_id)
                    values[spec.expert_id] = float(tensors[name][0])
            if not saved_ids.issubset(set(local_ids)):
                raise AssertionError(
                    "rank {} saved non-local experts {}".format(
                        rank, sorted(saved_ids - set(local_ids))))
            queue.put({
                "ok": True, "rank": rank, "local_ids": local_ids,
                "saved_ids": sorted(saved_ids), "values": values,
                "gathered_expert": gather_ok,
                "non_expert_shard_sizes": sorted({
                    int(t.numel()) for n, t in tensors.items()
                    if not (index.specs.get(n) and index.specs[n].is_expert)
                }),
            })
            return

        # Save two PEC generations.  The interleaved schedule makes
        # iteration 1 save global experts 0/3 and iteration 2 save 1/2.
        # Each rank then recovers its one missing local expert from the
        # previous version, covering both K_pec and N-K_pec.
        for iteration in (1, 2):
            _write_distributed_persist(
                iteration, rank, save_dir, model, index, pstate)
            if iteration == 1:
                _bump_expert_shards(model, index)

        for param in model.parameters():
            if getattr(param, "ds_tensor", None) is not None:
                param.ds_tensor.data.zero_()

        _pec, _local, canonical2 = _distributed_selection(rank, 2)
        plan2 = build_sharding_plan(
            index, pstate, canonical2, strategy="ee_an")
        storage_dir = os.path.join(
            save_dir, "iter_{:07d}".format(2), "moc")
        failed_nodes = {
            node.strip() for node in
            os.environ.get("MOC_FAILED_NODES", "").split(",")
            if node.strip()
        }
        healthy = str(rank) not in failed_nodes
        payload, _client = load_two_level(
            model=model, optimizer=None, index=index, plan=plan2,
            pstate=pstate, ep_groups=None, iteration=2,
            healthy=healthy, shm_root=None, storage_dir=storage_dir,
            storage_root=save_dir)
        if not payload:
            raise AssertionError("rank {} did not load a payload".format(rank))

        current_ids = set(canonical2.get(0, []))
        expected_values = {}
        for name, param in model.named_parameters():
            spec = index.specs.get(name)
            if spec is not None and spec.is_expert:
                value = 100.0 + spec.expert_id
                if spec.expert_id in current_ids:
                    value += 10.0
                expected = torch.full(
                    (param.full_numel if hasattr(param, "full_numel")
                     else int(param.ds_numel),),
                    value, dtype=param.ds_tensor.dtype)
            else:
                expected = originals[name].reshape(-1)[rank::world_size]
            actual = param.ds_tensor.data
            if not torch.equal(actual, expected):
                raise AssertionError(
                    "rank {} shard mismatch for {}: got {} expected {}"
                    .format(rank, name, actual.tolist(),
                            expected.tolist()))

        sources = payload.get("zero3_shard_sources") or {}
        filled_ids = set()
        for name in sources:
            spec = index.specs.get(name)
            if spec is not None and spec.is_expert:
                filled_ids.add(spec.expert_id)
        if not filled_ids:
            raise AssertionError(
                "rank {} did not recover any N-K_pec expert".format(rank))
        queue.put({
            "ok": True, "rank": rank, "local_ids": local_ids,
            "current_ids": sorted(current_ids),
            "filled_ids": sorted(filled_ids),
            "source_iterations": sorted({
                int(info.get("iteration", 0))
                for info in sources.values()
            }),
        })
    except Exception:
        queue.put({"ok": False, "rank": rank,
                   "error": traceback.format_exc()})
    finally:
        try:
            import torch.distributed as dist
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass


def _run_two_rank(mode):
    if not torch.distributed.is_available():
        raise unittest.SkipTest("torch.distributed is unavailable")
    try:
        context = mp.get_context("fork")
    except ValueError:
        raise unittest.SkipTest("fork multiprocessing is unavailable")
    root = tempfile.mkdtemp(prefix="moc_dist_")
    init_file = os.path.join(root, "gloo_init")
    save_dir = os.path.join(root, "ckpt")
    queue = context.Queue()
    old_iface = os.environ.get("GLOO_SOCKET_IFNAME")
    old_failed = os.environ.get("MOC_FAILED_NODES")
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    # Simulate a node failure: all ranks restart without their local tmpfs.
    os.environ["MOC_FAILED_NODES"] = "0,1"
    processes = [
        context.Process(
            target=_distributed_worker,
            args=(rank, 2, init_file, save_dir, queue, mode))
        for rank in range(2)
    ]
    results = []
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=120)
        for _ in processes:
            try:
                results.append(queue.get(timeout=10))
            except Exception:
                break
        if any(process.exitcode != 0 for process in processes):
            raise AssertionError(
                "distributed worker failed: {}".format(
                    [p.exitcode for p in processes]))
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)
        if old_iface is None:
            os.environ.pop("GLOO_SOCKET_IFNAME", None)
        else:
            os.environ["GLOO_SOCKET_IFNAME"] = old_iface
        if old_failed is None:
            os.environ.pop("MOC_FAILED_NODES", None)
        else:
            os.environ["MOC_FAILED_NODES"] = old_failed
        for base, dirs, files in os.walk(root, topdown=False):
            for name in files:
                try:
                    os.remove(os.path.join(base, name))
                except OSError:
                    pass
            for name in dirs:
                try:
                    os.rmdir(os.path.join(base, name))
                except OSError:
                    pass
        try:
            os.rmdir(root)
        except OSError:
            pass
    errors = [str(result.get("error")) for result in results
              if not result.get("ok")]
    if errors:
        raise AssertionError("\n".join(errors))
    if len(results) != 2:
        raise AssertionError(
            "expected two rank results, got {}".format(results))
    return {int(result["rank"]): result for result in results}


class TestZero3DistributedEPMapping(unittest.TestCase):
    def test_two_rank_ep_partitioning_and_local_mapping(self):
        results = _run_two_rank("mapping")
        self.assertEqual(results[0]["local_ids"], [0, 1])
        self.assertEqual(results[1]["local_ids"], [2, 3])
        self.assertTrue(set(results[0]["local_ids"]).isdisjoint(
            set(results[1]["local_ids"])))
        # The local expert tensors are never mixed across EP ranks.
        self.assertTrue(set(results[0]["values"]).isdisjoint(
            set(results[1]["values"])))
        self.assertTrue(results[0]["saved_ids"])
        self.assertTrue(results[1]["saved_ids"])
        self.assertFalse(results[0]["local_ids"] == results[1]["local_ids"])
        self.assertTrue(results[0]["gathered_expert"])
        self.assertTrue(results[1]["gathered_expert"])


class TestZero3DistributedFaultRecovery(unittest.TestCase):
    def test_multi_rank_moe_zero3_fault_recovery_k_and_n_minus_k(self):
        results = _run_two_rank("recovery")
        current = set()
        filled = set()
        for rank in (0, 1):
            current.update(results[rank]["current_ids"])
            filled.update(results[rank]["filled_ids"])
            self.assertTrue(results[rank]["filled_ids"])
        self.assertEqual(current, {1, 2})
        self.assertEqual(filled, {0, 3})
        self.assertEqual(current | filled, {0, 1, 2, 3})
        self.assertTrue(all(
            iteration == 1
            for result in results.values()
            for iteration in result["source_iterations"]))


class TestZero3OptimizerPECRoundTrip(unittest.TestCase):
    def test_stage3_save_mutate_load_preserves_pec_state(self):
        model = _FakeGPT()
        index = ModelParamIndex(model)
        base = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss = sum(param.sum() for param in model.parameters())
        loss.backward()
        base.step()

        class DeepSpeedZeroOptimizer_Stage3:
            def __init__(self, inner):
                self.inner = inner

            def state_dict(self):
                return self.inner.state_dict()

            def load_state_dict(self, state):
                self.inner.load_state_dict(state)

        optimizer = DeepSpeedZeroOptimizer_Stage3(base)
        saved, dropped = filter_optimizer_state_dict(
            optimizer, model, index, {0: [0]})
        self.assertEqual(dropped, 0, "ZeRO-3 keeps the full rank-local state")
        saved = copy.deepcopy(saved)
        kept_before = copy.deepcopy(saved["state"])
        handle, path = tempfile.mkstemp(prefix="moc_opt_", suffix=".pt")
        os.close(handle)
        try:
            torch.save(saved, path)
            saved = torch.load(path, map_location="cpu", weights_only=False)
        finally:
            os.remove(path)

        for state in base.state_dict()["state"].values():
            for value in state.values():
                if torch.is_tensor(value):
                    value.fill_(99.0)

        optimizer.load_state_dict(saved)
        restored = base.state_dict()["state"]
        for key, expected in kept_before.items():
            actual = restored[key]
            for field, value in expected.items():
                if torch.is_tensor(value):
                    self.assertTrue(torch.equal(actual[field], value))
        # The skipped-expert state is intentionally preserved in full under
        # ZeRO-3; the model shards are the PEC-filtered part.
        self.assertTrue(any(
            "experts.1" in name for name in index.specs))
        self.assertGreaterEqual(len(restored), len(kept_before))


class TestZero3SnapshotRecovery(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="moc_zero3_")
        self.save_dir = os.path.join(self.tmp, "ckpt")
        self.shm_root = os.path.join(self.tmp, "shm")
        self.model = _FakeGPT()
        self.originals = _make_zero3(self.model)
        self.index = ModelParamIndex(self.model)
        self.pstate = _make_pstate()

    def tearDown(self):
        for root, dirs, files in os.walk(self.tmp, topdown=False):
            for name in files:
                os.remove(os.path.join(root, name))
            for name in dirs:
                os.rmdir(os.path.join(root, name))
        os.rmdir(self.tmp)

    def _checkpoint(self, iteration, selection):
        plan = build_sharding_plan(
            self.index, self.pstate, selection, strategy="ee_an")
        engine = SnapshotEngine(
            model=self.model, index=self.index, plan=plan,
            pstate=self.pstate, save_dir=self.save_dir,
            shm_root=self.shm_root, k_snapshot=1, k_persist=1,
            optimizer=None, save_optimizer=False)
        engine.begin_snapshot(
            iteration=iteration, snapshot_selection=selection,
            persist_selection=selection,
            client_state={"iteration": iteration})
        engine.flush()
        return plan

    def _zero_partitions(self):
        for _name, param in self.model.named_parameters():
            param.ds_tensor.data.zero_()

    def _assert_restored(self):
        for name, original in self.originals.items():
            param = dict(self.model.named_parameters())[name]
            self.assertTrue(
                torch.equal(param.ds_tensor.data, original.reshape(-1)),
                "shard mismatch for {}".format(name))

    def _load(self, iteration, plan, healthy):
        storage_dir = os.path.join(
            self.save_dir, "iter_{:07d}".format(iteration), "moc")
        return load_two_level(
            model=self.model, optimizer=None, index=self.index, plan=plan,
            pstate=self.pstate, ep_groups=None, iteration=iteration,
            healthy=healthy, shm_root=self.shm_root,
            storage_dir=storage_dir, storage_root=self.save_dir)

    def test_tmpfs_and_storage_recovery(self):
        selection = {0: [0, 1]}
        plan = self._checkpoint(1, selection)
        self._zero_partitions()

        # Healthy node: restore from node-local tmpfs snapshot.
        payload, _ = self._load(1, plan, healthy=True)
        self.assertTrue(payload)
        self._assert_restored()

        # Simulated fault: no tmpfs, restore from distributed persist.
        self._zero_partitions()
        payload, _ = self._load(1, plan, healthy=False)
        self.assertTrue(payload)
        self._assert_restored()

    def test_missing_experts_filled_from_older_version(self):
        # Checkpoint 1 persists expert 0, checkpoint 2 persists expert 1.
        self._checkpoint(1, {0: [0]})
        plan2 = self._checkpoint(2, {0: [1]})
        self._zero_partitions()

        payload, _ = self._load(2, plan2, healthy=False)
        self.assertTrue(payload)
        # Expert 1 came from checkpoint 2, expert 0 from the older version.
        self._assert_restored()
        self.assertTrue(MoCIndex(self.save_dir).all_entries())
        self.assertTrue(_persist_subset(
            _PECStub(), {0: [1]}, 1))

    def test_sharded_save_reconstruct(self):
        from megatron.global_vars import set_args

        selection = {0: [0, 1]}
        plan = build_sharding_plan(
            self.index, self.pstate, selection, strategy="ee_an")
        previous = None
        try:
            try:
                from megatron.global_vars import get_args
                previous = get_args()
            except Exception:
                previous = None
            set_args(SimpleNamespace(
                save=self.save_dir, deepspeed=False, no_save_optim=True))
            save_moc_sharded(
                iteration=3, model=self.model, optimizer=None,
                client_state={"iteration": 3}, index=self.index, plan=plan,
                pstate=self.pstate, selected_by_layer=selection,
                metadata={"moc_layer_indices": [0], "num_experts": 2})

            payload, _ = load_moc_shard(
                3, self.index, plan, self.pstate, save_dir=self.save_dir)
            self.assertTrue(payload)
            self.assertTrue(payload.get("zero3"))
            self._zero_partitions()
            reconstruct_model(
                self.model, self.index, plan, self.pstate, payload)
            self._assert_restored()
        finally:
            if previous is not None:
                set_args(previous)
            else:
                set_args(None)




class TestChunk3Recovery(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="moc_chunk3_")
        self.pstate = _make_pstate()

    def tearDown(self):
        for root, dirs, files in os.walk(self.tmp, topdown=False):
            for name in files:
                os.remove(os.path.join(root, name))
            for name in dirs:
                os.rmdir(os.path.join(root, name))
        os.rmdir(self.tmp)

    def test_storage_prefers_complete_shard_over_persist(self):
        directory = os.path.join(self.tmp, "iter_0000001", "moc")
        os.makedirs(directory)
        torch.save(
            {"marker": "persist"},
            os.path.join(directory,
                         "persist_dp0000_tp0000_pp0000_iter0000001.pt"))
        torch.save(
            {"marker": "shard"},
            os.path.join(directory, "shard_dp0000_tp00_pp00.pt"))
        payload = _load_storage_payload(1, self.pstate, directory)
        self.assertEqual(payload["marker"], "shard")

    def test_tmpfs_restores_full_metadata(self):
        metadata = {
            "schema": 2,
            "k_snapshot": 2,
            "k_persist": 1,
            "generation": 7,
            "sharding_strategy": "ee_an",
            "snapshot_expert_ids": [[0, 1]],
            "checkpointed_expert_ids": [[0, 1]],
        }
        path = os.path.join(
            self.tmp,
            "snapshot_dp0000_tp0000_pp0000_iter0000003_deadbeef.pt")
        torch.save({
            "iteration": 3,
            "selection": {0: [0]},
            "tensors": {},
            "optimizer": {},
            "client_state": {},
            "moc_metadata": metadata,
            "dp_rank": 0,
            "tp_rank": 0,
            "pp_rank": 0,
        }, path)
        payload = _load_tmpfs_snapshot(self.tmp, self.pstate, 3, None)
        self.assertEqual(payload["moc_metadata"], metadata)

    def test_zero2_payload_into_zero3_model_raises(self):
        model = _FakeGPT()
        _make_zero3(model)
        index = ModelParamIndex(model)
        directory = os.path.join(self.tmp, "iter_0000001", "moc")
        os.makedirs(directory)
        torch.save({
            "iteration": 1,
            "model": {"language_model.encoder.layers.0.norm.weight":
                      torch.ones(8)},
            "moc_metadata": {
                "moe_layer_indices": [0],
                "experts_per_layer": {"0": 2},
                "checkpointed_expert_ids": [[0]],
                "num_experts": 2,
            },
            "zero3": False,
        }, os.path.join(
            directory,
            "persist_dp0000_tp0000_pp0000_iter0000001.pt"))
        with self.assertRaises(MoCCheckpointFormatError):
            load_two_level(
                model, None, index, None, self.pstate, None,
                iteration=1, healthy=False, shm_root=None,
                storage_dir=directory, storage_root=self.tmp)




class TestZero3ShardIdentity(unittest.TestCase):
    def setUp(self):
        self.model = _FakeGPT()
        self.originals = _make_zero3(self.model)
        self.index = ModelParamIndex(self.model)
        self.pstate = _make_pstate()
        self.tensors, self.metadata = collect_local_shards(
            self.model, {0: [0, 1]}, index=self.index, pstate=self.pstate)

    def _payload(self, metadata):
        return {
            "model": self.tensors,
            "zero3_shards": metadata,
            "zero3": True,
        }

    def _load(self, metadata):
        load_local_shards(
            self.model, self._payload(metadata),
            index=self.index, pstate=self.pstate)

    def test_rejects_shard_identity_mismatch(self):
        for field, value in (
                ("ds_id", 999),
                ("param_shape", [1, 2, 3]),
                ("partition_rank", 7),
                ("partition_world_size", 9),
                ("shard_shape", [1, 2, 3])):
            metadata = {
                key: dict(info) for key, info in self.metadata.items()}
            metadata["language_model.embedding"][field] = value
            with self.assertRaisesRegex(ValueError, field):
                self._load(metadata)

    def test_rejects_missing_metadata_and_offloaded_shard(self):
        with self.assertRaisesRegex(ValueError, "missing metadata"):
            self._load({key: info for key, info in self.metadata.items()
                        if key != "language_model.embedding"})

        param = dict(self.model.named_parameters())["language_model.embedding"]
        param.ds_status = SimpleNamespace(name="NOT_AVAILABLE")
        # Normal freed ZeRO-3 parameters still have a readable local shard.
        self._load(self.metadata)
        del param.ds_status

        param.ds_tensor.status = SimpleNamespace(name="NOT_AVAILABLE")
        with self.assertRaisesRegex(RuntimeError, "offloaded"):
            self._load(self.metadata)
        del param.ds_tensor.status

        param.ds_tensor.data = torch.empty(0)
        with self.assertRaisesRegex(RuntimeError, "empty"):
            self._load(self.metadata)


class TestRankScopedPersist(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="moc_rank_")
        self.save_dir = os.path.join(self.tmp, "ckpt")
        self.shm_root = os.path.join(self.tmp, "shm")
        self.model = _FakeGPT()
        _make_zero3(self.model)
        self.index = ModelParamIndex(self.model)
        self.pstate = _make_pstate(
            dp_rank=0, dp_size=1, ep_rank=0, ep_size=1,
            tp_rank=1, tp_size=2, pp_rank=2, pp_size=2)
        self.selection = {0: [0, 1]}
        self.plan = build_sharding_plan(
            self.index, self.pstate, self.selection, strategy="ee_an")
        self.tensors, self.metadata = collect_local_shards(
            self.model, self.selection, index=self.index, pstate=self.pstate)

    def tearDown(self):
        for root, dirs, files in os.walk(self.tmp, topdown=False):
            for name in files:
                os.remove(os.path.join(root, name))
            for name in dirs:
                os.rmdir(os.path.join(root, name))
        os.rmdir(self.tmp)

    def test_persist_filename_and_index_rank_filter(self):
        buf = SimpleNamespace(
            iteration=5, tensors=self.tensors, zero3=True,
            zero3_shards=self.metadata,
            persist_selection=self.selection,
            snapshot_selection=self.selection,
            k_persist=1, k_snapshot=1,
            optimizer_state={}, client_state={})
        path = write_persist(
            buf, self.plan, self.pstate, self.index, self.save_dir)
        self.assertIn(
            "persist_dp0000_tp0001_pp0002_iter0000005.pt",
            os.path.basename(path))
        moc_dir = os.path.dirname(path)
        self.assertIn(
            "persist_index_dp0000_tp0001_pp0002.json",
            os.listdir(moc_dir))

        entries = MoCIndex(self.save_dir).all_entries(
            dp_rank=0, tp_rank=1, pp_rank=2)
        self.assertTrue(entries)
        self.assertTrue(all(
            entry.tp_rank == 1 and entry.pp_rank == 2
            for entry in entries))
        self.assertFalse(MoCIndex(self.save_dir).all_entries(
            dp_rank=0, tp_rank=0, pp_rank=2))

    def test_snapshot_filename_and_cleanup_are_rank_scoped(self):
        engine = SnapshotEngine(
            model=self.model, index=self.index, plan=self.plan,
            pstate=self.pstate, save_dir=self.save_dir,
            shm_root=self.shm_root, optimizer=None, save_optimizer=False,
            start_persist_thread=False)
        buf = SimpleNamespace(
            iteration=7, snapshot_selection=self.selection,
            tensors=self.tensors, optimizer_state={}, client_state={},
            zero3=True, zero3_shards=self.metadata)
        engine._spill_to_shm(buf)
        self.assertIn(
            "snapshot_dp0000_tp0001_pp0002_iter0000007_",
            os.path.basename(buf.snapshot_path))

        other = os.path.join(
            self.shm_root,
            "snapshot_dp0000_tp0000_pp0002_iter0000007_dead.pt")
        with open(other, "wb"):
            pass
        for idx in range(6):
            with open(os.path.join(
                    self.shm_root,
                    "snapshot_dp0000_tp0001_pp0002_iter{:07d}_x.pt"
                    .format(idx)), "wb"):
                pass
        engine._cleanup_shm()
        self.assertTrue(os.path.exists(other))
        remaining = [
            name for name in os.listdir(self.shm_root)
            if name.startswith("snapshot_dp0000_tp0001_pp0002_")
        ]
        self.assertLessEqual(len(remaining), max(3, engine.buffers.num_buffers))


class TestZero3OptimizerState(unittest.TestCase):
    def test_full_rank_local_state_is_preserved(self):
        class DeepSpeedZeroOptimizer_Stage3:
            def state_dict(self):
                return {
                    "state": {0: {"exp_avg": torch.ones(2)}},
                    "fp32_flat_groups": [torch.ones(2)],
                    "optimizer_state_dict": {"state": {}},
                }

        state, dropped = filter_optimizer_state_dict(
            DeepSpeedZeroOptimizer_Stage3(), None, None, {0: [0]})
        self.assertEqual(dropped, 0)
        self.assertIn("state", state)
        self.assertIn("fp32_flat_groups", state)
        self.assertIn("optimizer_state_dict", state)


class _PECStub:
    moe_layer_indices = [0]

    def __init__(self):
        self.k_persist = 1


if __name__ == "__main__":
    unittest.main()
