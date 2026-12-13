"""Unit tests for the MoC sharding, PEC, and async two-level implementation."""

import contextlib
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

# The repository's top-level ``megatron/__init__.py`` imports DeepSpeed, which
# is not available in CPU-only unit-test environments. Load only the
# ``megatron.moc`` subpackage by registering a path-only parent package.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if "megatron" not in sys.modules:
    _megatron_pkg = types.ModuleType("megatron")
    _megatron_pkg.__path__ = [os.path.join(_REPO_ROOT, "megatron")]
    sys.modules["megatron"] = _megatron_pkg

import torch
import torch.nn as nn

from megatron.moc.dist_optimizer import (
    load_parameter_state,
    save_parameter_state,
)
from megatron.moc.dynamic_k import DynamicKManager
from megatron.moc.expert_selection import ep_local_experts, sequential_select
from megatron.moc.fault_detector import FaultDetector
from megatron.moc.optimizer_state import (
    build_index_to_name,
    filter_optimizer_state_dict,
)
from megatron.moc.index import MoCIndex
from megatron.moc.parallel_state import (
    MoCParallelState,
    get_local_expert_indices,
    local_to_global_expert_indices,
)
from megatron.moc.param_index import ModelParamIndex
from megatron.moc.pec import (
    PartialExpertsCheckpointer,
    canonical_union_selection,
    compute_checkpoint_size,
    filter_state_dict_for_pec,
)
from megatron.moc.persist import write_persist
from megatron.moc.plt_tracker import PLTTracker
from megatron.moc.recovery import load_two_level, missing_experts_per_layer
from megatron.moc.sharding import build_sharding_plan, plan_is_adaptive_needed
from megatron.moc.snapshot import SnapshotEngine
from megatron.moc.token_accounting import TokenAccounting
from megatron.moc.two_level_manager import (
    BufferStatus,
    CheckpointBuffer,
    TripleBufferManager,
)


class FakeExpert(nn.Module):
    def __init__(self, rows=8, cols=2):
        super().__init__()
        self.w = nn.Parameter(
            torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols))


class FakeMoE(nn.Module):
    def __init__(self, n_experts, rows=8, cols=2):
        super().__init__()
        self.router = nn.Linear(cols, n_experts, bias=False)
        self.experts = nn.ModuleList(
            [FakeExpert(rows, cols) for _ in range(n_experts)])
        self.num_experts = n_experts


class FakeLayer(nn.Module):
    def __init__(self, n_experts, rows=8, cols=2):
        super().__init__()
        self.mlp = FakeMoE(n_experts, rows, cols)
        self.norm = nn.LayerNorm(cols)


class FakeModel(nn.Module):
    def __init__(self, n_layers=2, n_experts=2):
        super().__init__()
        self.layers = nn.ModuleList(
            [FakeLayer(n_experts) for _ in range(n_layers)])


def _pstate(dp_rank=0, dp_size=4, ep_rank=0, ep_size=2):
    return MoCParallelState(
        dp_rank=dp_rank, dp_size=dp_size,
        ep_rank=ep_rank, ep_size=ep_size,
        tp_rank=0, tp_size=1,
        pp_rank=0, pp_size=1,
        global_rank=dp_rank, global_size=dp_size,
    )


class TestLayerAwarePEC(unittest.TestCase):
    def test_filter_is_layer_aware(self):
        model = FakeModel(n_layers=2, n_experts=2)
        index = ModelParamIndex(model)
        state_dict = model.state_dict()

        out = filter_state_dict_for_pec(state_dict, {0: [0]}, index=index)

        self.assertIn("layers.0.mlp.experts.0.w", out)
        self.assertNotIn("layers.0.mlp.experts.1.w", out)
        # Same expert id in another layer must be dropped.
        self.assertNotIn("layers.1.mlp.experts.0.w", out)
        self.assertNotIn("layers.1.mlp.experts.1.w", out)
        # Non-expert parameters are always retained.
        self.assertIn("layers.0.norm.weight", out)
        self.assertIn("layers.0.mlp.router.weight", out)

    def test_filter_nested_checkpoint_dict(self):
        model = FakeModel(n_layers=2, n_experts=2)
        index = ModelParamIndex(model)
        state_dict = model.state_dict()
        nested = {
            "layers": {
                "0": {"mlp": {"experts": {
                    "0": {"w": state_dict["layers.0.mlp.experts.0.w"]},
                    "1": {"w": state_dict["layers.0.mlp.experts.1.w"]},
                }}},
                "1": {"mlp": {"experts": {
                    "0": {"w": state_dict["layers.1.mlp.experts.0.w"]},
                    "1": {"w": state_dict["layers.1.mlp.experts.1.w"]},
                }}},
            },
            "layers.0.norm.weight": state_dict["layers.0.norm.weight"],
        }

        out = filter_state_dict_for_pec(nested, {0: [0]}, index=index)

        self.assertIn("0", out["layers"]["0"]["mlp"]["experts"])
        self.assertNotIn("1", out["layers"]["0"]["mlp"]["experts"])
        layer1 = out["layers"].get("1", {})
        self.assertNotIn(
            "0", layer1.get("mlp", {}).get("experts", {}))
        self.assertIn("layers.0.norm.weight", out)


class TestSequentialSelection(unittest.TestCase):
    def test_ep_local_and_advance_by_k(self):
        res0 = sequential_select(
            8, 2, layer_idx=0, checkpoint_idx=0, rank=0,
            ep_rank=0, ep_size=2)
        res1 = sequential_select(
            8, 2, layer_idx=0, checkpoint_idx=1, rank=0,
            ep_rank=0, ep_size=2)

        self.assertEqual(res0, [0, 1])
        self.assertEqual(res1, [2, 3])
        self.assertTrue(set(res0).isdisjoint(res1))

        odd = sequential_select(
            8, 2, layer_idx=0, checkpoint_idx=0, rank=0,
            ep_rank=1, ep_size=2)
        self.assertEqual(odd, [4, 5])


class TestShardingPlan(unittest.TestCase):
    def test_ee_splits_expert_across_ep_groups(self):
        model = FakeModel(n_layers=1, n_experts=2)
        index = ModelParamIndex(model)
        pstate = _pstate(dp_rank=0, dp_size=4, ep_rank=0, ep_size=2)

        plan = build_sharding_plan(
            index, pstate, {0: [0]}, strategy="ee")

        key = "layers.0.mlp.experts.0.w"
        shard_rank0 = plan.owns(0, key)
        shard_rank2 = plan.owns(2, key)
        self.assertIsNotNone(shard_rank0)
        self.assertIsNotNone(shard_rank2)
        self.assertEqual((shard_rank0.start, shard_rank0.end), (0, 4))
        self.assertEqual((shard_rank2.start, shard_rank2.end), (4, 8))
        self.assertIsNone(plan.owns(1, key))
        self.assertIsNone(plan.owns(3, key))
        # EN disabled: non-expert modules stay on rank 0.
        self.assertIn("layers.0.norm.weight", plan.assignments[0])

    def test_en_splits_non_expert_buckets(self):
        model = FakeModel(n_layers=2, n_experts=2)
        index = ModelParamIndex(model)
        pstate = _pstate(dp_rank=0, dp_size=2, ep_rank=0, ep_size=2)

        plan = build_sharding_plan(
            index, pstate, {0: [0], 1: [0]}, strategy="ee_en")

        owners = set(plan.bucket_owner.values())
        self.assertEqual(owners, {0, 1})
        # Every non-expert parameter is assigned exactly once.
        all_non_expert = [
            key for key, spec in index.specs.items() if not spec.is_expert
        ]
        assigned = [
            key for rank in plan.assignments for key in plan.assignments[rank]
            if not index.specs[key].is_expert
        ]
        self.assertEqual(sorted(assigned), sorted(all_non_expert))

    def test_adaptive_condition(self):
        # (K * N_moe) not divisible by D_ep.
        self.assertTrue(plan_is_adaptive_needed(1, 12, 8, 8))
        # Per-EP count not divisible by D_dp.
        self.assertTrue(plan_is_adaptive_needed(4, 12, 8, 4))
        # Balanced: K*N_moe = 32, 32 % 4 == 0 and 8 % 8 == 0.
        self.assertFalse(plan_is_adaptive_needed(2, 16, 8, 4))


class TestCheckpointSize(unittest.TestCase):
    def test_pec_size_formula(self):
        model = FakeModel(n_layers=1, n_experts=2)
        index = ModelParamIndex(model)

        size = compute_checkpoint_size(
            index, {0: [0]}, bw_bytes=2, bo_bytes=12, optimizer_shard=1)

        p_ne = index.non_expert_numel()
        p_e = index.expert_numel()
        self.assertEqual(size["P_ne"], p_ne)
        self.assertEqual(size["P_e_total"], p_e)
        self.assertEqual(size["P_e_kept"], p_e // 2)
        kept_total = p_ne + p_e // 2
        self.assertEqual(size["weights_bytes"], kept_total * 2)
        self.assertEqual(size["optimizer_bytes"], kept_total * 12)
        self.assertEqual(size["total_bytes"], kept_total * 14)


class TestOptimizerPEC(unittest.TestCase):
    def test_filter_drops_unsaved_expert_state(self):
        model = FakeModel(n_layers=1, n_experts=2)
        index = ModelParamIndex(model)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        loss = sum(param.sum() for param in model.parameters())
        loss.backward()
        optimizer.step()

        filtered, dropped = filter_optimizer_state_dict(
            optimizer, model, index, {0: [0]})

        index_to_name = build_index_to_name(model, optimizer)
        name_to_index = {name: idx for idx, name in index_to_name.items()}
        expert0 = name_to_index["layers.0.mlp.experts.0.w"]
        expert1 = name_to_index["layers.0.mlp.experts.1.w"]
        norm = name_to_index["layers.0.norm.weight"]

        self.assertEqual(dropped, 1)
        self.assertIn(expert0, filtered["state"])
        self.assertNotIn(expert1, filtered["state"])
        self.assertIn(norm, filtered["state"])


class TestShardedSave(unittest.TestCase):
    def test_save_load_roundtrip(self):
        import tempfile
        import types as _types

        model = FakeModel(n_layers=1, n_experts=2)
        index = ModelParamIndex(model)
        pstate = _pstate(dp_rank=0, dp_size=2, ep_rank=0, ep_size=2)
        selection = {0: [0]}
        plan = build_sharding_plan(index, pstate, selection, strategy="ee_en")

        with tempfile.TemporaryDirectory() as directory:
            args = _types.SimpleNamespace(save=directory, deepspeed=False)
            stub = _types.ModuleType("megatron.global_vars")
            stub.get_args = lambda: args
            old = sys.modules.get("megatron.global_vars")
            sys.modules["megatron.global_vars"] = stub
            try:
                from megatron.moc.ds_checkpoint import (
                    load_moc_shard,
                    save_moc_sharded,
                )
                save_moc_sharded(
                    iteration=10, model=model, optimizer=None,
                    client_state={"iteration": 10}, index=index,
                    plan=plan, pstate=pstate, selected_by_layer=selection,
                    metadata={"checkpointed_expert_ids": [[0]]},
                )
                payload, client = load_moc_shard(10, index, plan, pstate)
            finally:
                if old is None:
                    sys.modules.pop("megatron.global_vars", None)
                else:
                    sys.modules["megatron.global_vars"] = old

        self.assertIsNotNone(payload)
        self.assertEqual(payload["dp_rank"], 0)
        self.assertEqual(client["iteration"], 10)
        self.assertTrue(payload["model"])
        self.assertTrue(
            set(payload["model"]).issubset(set(plan.assignments[0])))


class TestTripleBufferManagerV2(unittest.TestCase):
    def test_state_transitions_and_recovery_reuse(self):
        mgr = TripleBufferManager(num_buffers=3)

        b0 = mgr.acquire_snapshot_buffer()
        self.assertEqual(b0.status, BufferStatus.SNAPSHOT)
        self.assertTrue(b0.in_progress)
        mgr.snapshot_finished(b0)
        self.assertEqual(b0.status, BufferStatus.PERSIST)

        b1 = mgr.acquire_snapshot_buffer()
        mgr.snapshot_finished(b1)
        self.assertEqual(b1.status, BufferStatus.SNAPSHOT_DONE)
        self.assertIs(mgr.wait_for_persist(), b0)

        mgr.persist_finished(b0, success=True)
        self.assertEqual(b0.status, BufferStatus.RECOVERY)
        self.assertEqual(b1.status, BufferStatus.PERSIST)

        mgr.persist_finished(b1, success=True)
        self.assertEqual(b1.status, BufferStatus.RECOVERY)
        self.assertIs(mgr.get_recovery_buffer(), b1)

        free = mgr.acquire_snapshot_buffer(block=False)
        self.assertEqual(free.buffer_id, 2)
        reused = mgr.acquire_snapshot_buffer(block=False)
        self.assertEqual(reused.buffer_id, 0)
        self.assertIsNone(mgr.acquire_snapshot_buffer(block=False))


class FakeStream:
    def __init__(self):
        self.entered = 0


class FakeEvent:
    def __init__(self):
        self.recorded = 0
        self.synchronized = 0
        self._done = threading.Event()

    def record(self, stream=None):
        self.recorded += 1
        self._done.set()

    def synchronize(self):
        self.synchronized += 1
        self._done.wait(timeout=5)

    def query(self):
        return self._done.is_set()


class RecordingSnapshotEngine(SnapshotEngine):
    def __init__(self, *args, **kwargs):
        self.fake_stream = FakeStream()
        self.fake_event = FakeEvent()
        self.pinned_allocations = 0
        super().__init__(*args, **kwargs)

    def _cuda_enabled(self):
        return True

    def _new_stream(self):
        return self.fake_stream

    def _new_event(self):
        return self.fake_event

    def _stream_context(self, stream):
        return contextlib.nullcontext()

    def _allocate_pinned(self, tensor):
        self.pinned_allocations += 1
        return torch.empty_like(tensor)


class TestSnapshotEngineV2(unittest.TestCase):
    def test_pinned_allocation_requests_pin_memory(self):
        engine = SnapshotEngine.__new__(SnapshotEngine)
        engine._cuda_enabled = lambda: True
        with mock.patch(
                "torch.empty", return_value=torch.zeros(2)) as empty:
            engine._allocate_pinned(torch.zeros(2))
        self.assertTrue(empty.call_args.kwargs.get("pin_memory"))

    def test_pinned_buffers_and_event_sync(self):
        model = FakeModel(n_layers=1, n_experts=2)
        index = ModelParamIndex(model)
        pstate = _pstate(dp_rank=0, dp_size=1, ep_rank=0, ep_size=1)
        selection = {0: [0]}
        plan = build_sharding_plan(
            index, pstate, selection, strategy="ee_en")

        with tempfile.TemporaryDirectory() as directory:
            engine = RecordingSnapshotEngine(
                model=model, index=index, plan=plan, pstate=pstate,
                save_dir=directory, shm_root=directory,
                k_snapshot=1, k_persist=1,
                start_persist_thread=False,
            )
            buf = engine.begin_snapshot(
                iteration=0,
                snapshot_selection=selection,
                persist_selection=selection,
                client_state={"iteration": 0},
            )
            engine.wait_before_update()

            for _ in range(200):
                if buf.snapshot_path and buf.event.synchronized >= 1:
                    break
                time.sleep(0.01)

            self.assertGreaterEqual(engine.fake_event.recorded, 1)
            self.assertGreaterEqual(engine.fake_event.synchronized, 1)
            self.assertGreater(engine.pinned_allocations, 0)
            self.assertTrue(buf.tensors)
            self.assertTrue(buf.pinned)
            self.assertIsNotNone(buf.snapshot_path)
            self.assertTrue(os.path.exists(buf.snapshot_path))
            self.assertIn("layers.0.mlp.experts.0.w", buf.tensors)


class TestPersistV2(unittest.TestCase):
    def test_write_persist_filters_kpersist(self):
        model = FakeModel(n_layers=1, n_experts=2)
        index = ModelParamIndex(model)
        pstate = _pstate(dp_rank=0, dp_size=1, ep_rank=0, ep_size=1)
        selection = {0: [0, 1]}
        plan = build_sharding_plan(
            index, pstate, selection, strategy="ee_en")
        state_dict = model.state_dict()
        tensors = {
            key: state_dict[key]
            for key in plan.assignments[0]
            if key in state_dict
        }
        buf = CheckpointBuffer(
            buffer_id=0, iteration=3, tensors=tensors,
            snapshot_selection=selection, persist_selection={0: [0]},
            k_persist=1,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = write_persist(buf, plan, pstate, index, directory)
            payload = torch.load(path, weights_only=False)

        keys = payload["model"]
        self.assertIn("layers.0.mlp.experts.0.w", keys)
        self.assertNotIn("layers.0.mlp.experts.1.w", keys)
        self.assertIn("layers.0.norm.weight", keys)
        self.assertEqual(
            payload["moc_metadata"]["persisted_expert_ids"], [[0]])


class TestPerLayerMissingExperts(unittest.TestCase):
    def test_schema_v2_per_layer(self):
        metadata = {
            "moe_layer_indices": [0, 1],
            "experts_per_layer": {"0": 2, "1": 4},
            "checkpointed_expert_ids": [[0], [1, 2]],
            "num_experts": 4,
        }
        missing = missing_experts_per_layer(metadata)
        self.assertEqual(missing, {0: {1}, 1: {0, 3}})

    def test_legacy_flat_metadata(self):
        metadata = {
            "num_moe_layers": 2,
            "num_experts": 4,
            "checkpointed_expert_ids": [[0, 1], [2]],
        }
        missing = missing_experts_per_layer(metadata)
        self.assertEqual(missing, {0: {2, 3}, 1: {0, 1, 3}})


class TestMoCIndexVersionResolution(unittest.TestCase):
    def test_newest_iteration_per_key_and_selection(self):
        with tempfile.TemporaryDirectory() as root:
            def write(iteration, keys, selection, dp_rank=0):
                directory = os.path.join(
                    root, "iter_{:07d}".format(iteration), "moc")
                os.makedirs(directory, exist_ok=True)
                data = {
                    "iteration": iteration,
                    "file": "persist_dp{:04d}_iter{:07d}.pt".format(
                        dp_rank, iteration),
                    "dp_rank": dp_rank,
                    "keys": keys,
                    "selection": selection,
                }
                path = os.path.join(
                    directory,
                    "persist_index_dp{:04d}.json".format(dp_rank))
                with open(path, "w") as handle:
                    json.dump(data, handle)

            write(5, ["old.key", "shared.key"], {"0": [0]})
            write(7, ["shared.key", "new.key"], {"0": [1]})
            write(7, ["rank1.key"], {"0": [0]}, dp_rank=1)

            index = MoCIndex(root).load()
            self.assertEqual(index["old.key"].iteration, 5)
            self.assertEqual(index["shared.key"].iteration, 7)
            self.assertEqual(index["new.key"].iteration, 7)
            self.assertTrue(index["shared.key"].file.endswith("iter0000007.pt"))

            selection = MoCIndex(root).latest_selection()
            self.assertEqual(selection, {0: [0, 1]})

            entries = MoCIndex(root).entries_for_key("shared.key")
            self.assertTrue(any(entry.iteration == 7 for entry in entries))


class FakeGate(nn.Module):
    def __init__(self, counts):
        super().__init__()
        self.register_buffer(
            "counts", torch.tensor(counts, dtype=torch.float32))

    def forward(self, x):
        return None, None, self.counts


class GatedMoE(nn.Module):
    def __init__(self, counts):
        super().__init__()
        self.gate = FakeGate(counts)
        self.experts = nn.ModuleList([FakeExpert() for _ in range(4)])
        self.num_experts = 4
        self.local_expert_indices = [0, 1, 2, 3]

    def forward(self, x):
        return self.gate(x)[-1]


class GatedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([
            GatedMoE([2, 3, 0, 1]),
            GatedMoE([1, 0, 4, 0]),
        ])


class TestTokenAccounting(unittest.TestCase):
    def test_gate_hooks_accumulate_per_layer(self):
        model = GatedModel()
        lookup = {
            id(model.layers[0]): 0,
            id(model.layers[1]): 1,
        }
        accounting = TokenAccounting()
        accounting.attach(model, lookup)
        try:
            model.layers[0](torch.zeros(1, 2))
            model.layers[1](torch.zeros(1, 2))
            counts = accounting.snapshot()
            self.assertEqual(counts[0], {0: 2, 1: 3, 3: 1})
            self.assertEqual(counts[1], {0: 1, 2: 4})
            self.assertEqual(
                accounting.snapshot_global(), accounting.snapshot())
            accounting.reset()
            self.assertEqual(accounting.snapshot(), {})
        finally:
            accounting.detach()


class SwitchLikeMoE(nn.Module):
    """SwitchMLP-like module with cumulative token counts and no expert attrs."""

    def __init__(self, counts):
        super().__init__()
        self.router = nn.Linear(2, len(counts), bias=False)
        self.experts = nn.ModuleList([FakeExpert() for _ in counts])
        self._counts = list(counts)

    def reset_token_counts(self):
        self._counts = [0] * len(self.experts)

    def get_token_counts(self):
        return list(self._counts)

    def forward(self, x):
        return x


class TestTokenAccountingSwitch(unittest.TestCase):
    def test_module_hook_uses_expert_container_size(self):
        moe = SwitchLikeMoE([3, 4, 0, 1])
        accounting = TokenAccounting()
        accounting.attach(moe, {id(moe): 0})
        try:
            moe(torch.zeros(1, 2))
            self.assertEqual(accounting.snapshot()[0], {0: 3, 1: 4, 3: 1})
        finally:
            accounting.detach()


class TestPLTAndDynamicK(unittest.TestCase):
    def test_record_from_counts_and_on_fault(self):
        tracker = PLTTracker(threshold=0.3)
        plt_value = tracker.record_from_counts(
            {0: {0: 8, 1: 2}, 1: {0: 5, 1: 5}},
            {0: [0], 1: [1]},
        )
        self.assertAlmostEqual(plt_value, 0.35)
        self.assertAlmostEqual(tracker.plt(), 0.35)

        manager = DynamicKManager(
            initial_k=1, max_k=8, threshold=0.3, plt_tracker=tracker)
        self.assertEqual(manager.on_fault(0), 2)
        self.assertEqual(manager.on_fault(0), 2)  # idempotent per fault
        self.assertEqual(manager.on_fault(1), 4)
        self.assertEqual(manager.on_fault(2), 8)
        self.assertEqual(manager.on_fault(3), 8)  # capped

    def test_below_threshold_does_not_increase(self):
        tracker = PLTTracker(threshold=0.0375)
        tracker.record_fault(0, lost_tokens=1, total_tokens=100)
        manager = DynamicKManager(
            initial_k=1, max_k=8, threshold=0.0375, plt_tracker=tracker)
        self.assertEqual(manager.on_fault(0), 1)


class _FakeAccounting:
    def __init__(self, counts):
        self.counts = counts
        self.reset_called = False

    def snapshot(self):
        return self.counts

    def reset(self):
        self.reset_called = True


class TestFaultDetectorV2(unittest.TestCase):
    def test_fault_uses_measured_counts(self):
        tracker = PLTTracker(threshold=0.1)
        manager = DynamicKManager(
            initial_k=1, max_k=4, threshold=0.1, plt_tracker=tracker)
        accounting = _FakeAccounting({0: {0: 8, 1: 2}})
        args = types.SimpleNamespace(
            moc_plt_tracker=tracker,
            moc_token_accounting=accounting,
            moc_current_selection={0: [0]},
            moc_dynamic_k_manager=manager,
            moc_pec_k=1,
            moc_ksnapshot=1,
            moc_kpersist=1,
            moc_dynamic_k_history=[],
            moc_token_counter=None,
            moc_expert_update_counter=None,
            moc_plt=0.0,
        )

        value = FaultDetector().record_fault(
            args, saved_by_layer={0: [0]}, num_experts=2,
            fault_index=3)

        self.assertAlmostEqual(value, 0.2)
        self.assertGreaterEqual(manager.k, 2)
        self.assertTrue(accounting.reset_called)


class TestOlderPayloadFallback(unittest.TestCase):
    def test_restarted_rank_uses_newest_older_persist(self):
        model = FakeModel(n_layers=1, n_experts=2)
        index = ModelParamIndex(model)
        pstate = _pstate(dp_rank=0, dp_size=1, ep_rank=0, ep_size=1)
        selection = {0: [0]}
        plan = build_sharding_plan(
            index, pstate, selection, strategy="ee_en")

        with tempfile.TemporaryDirectory() as root:
            older = os.path.join(root, "iter_0000005", "moc")
            os.makedirs(older)
            tensors = {
                key: torch.full(index.specs[key].shape, 9.0)
                for key in plan.assignments[0]
            }
            torch.save({
                "iteration": 5,
                "model": tensors,
                "client_state": {"iteration": 5},
                "moc_metadata": {
                    "moe_layer_indices": [0],
                    "experts_per_layer": {"0": 2},
                    "checkpointed_expert_ids": [[0]],
                    "num_experts": 2,
                    "sharding_strategy": "ee_en",
                },
            }, os.path.join(older, "persist_dp0000_iter0000005.pt"))

            # The current iteration directory is missing entirely.
            current = os.path.join(root, "iter_0000007", "moc")
            payload, _ = load_two_level(
                model, None, index, plan, pstate, None,
                iteration=7, healthy=False, shm_root=None,
                storage_dir=current, storage_root=root)

            self.assertTrue(payload)
            self.assertEqual(model.layers[0].norm.weight[0].item(), 9.0)
            self.assertEqual(
                model.layers[0].mlp.experts[0].w[0, 0].item(), 9.0)


class TestAsyncOptimizerPersist(unittest.TestCase):
    def test_async_persist_restores_optimizer_state(self):
        model = FakeModel(n_layers=1, n_experts=2)
        index = ModelParamIndex(model)
        pstate = _pstate(dp_rank=0, dp_size=1, ep_rank=0, ep_size=1)
        selection = {0: [0]}
        plan = build_sharding_plan(
            index, pstate, selection, strategy="ee_en")
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss = sum(param.sum() for param in model.parameters())
        loss.backward()
        optimizer.step()

        with tempfile.TemporaryDirectory() as directory:
            engine = SnapshotEngine(
                model=model, index=index, plan=plan, pstate=pstate,
                save_dir=directory, shm_root=directory,
                k_snapshot=1, k_persist=1,
                start_persist_thread=False, optimizer=optimizer,
            )
            buf = engine.begin_snapshot(
                iteration=0,
                snapshot_selection=selection,
                persist_selection=selection,
                client_state={"iteration": 0},
                optimizer=optimizer,
            )
            engine.wait_before_update()
            self.assertTrue(buf.optimizer_state)
            self.assertGreater(buf.optimizer_dropped, 0)
            for _ in range(200):
                if buf.snapshot_path:
                    break
                time.sleep(0.01)
            self.assertTrue(buf.snapshot_path)
            tmpfs_payload = torch.load(
                buf.snapshot_path, weights_only=False)
            self.assertTrue(tmpfs_payload["optimizer"])

            path = write_persist(buf, plan, pstate, index, directory)
            payload = torch.load(path, weights_only=False)
            self.assertTrue(payload["optimizer"])
            self.assertTrue(payload["optimizer"]["state"])

            restored_model = FakeModel(n_layers=1, n_experts=2)
            restored_index = ModelParamIndex(restored_model)
            restored_plan = build_sharding_plan(
                restored_index, pstate, selection, strategy="ee_en")
            restored_optimizer = torch.optim.Adam(
                restored_model.parameters(), lr=1e-3)
            parameter_state_calls = []
            restored_optimizer.load_parameter_state = (
                lambda path: parameter_state_calls.append(path))

            storage_dir = os.path.join(
                directory, "iter_0000000", "moc")
            load_two_level(
                restored_model, restored_optimizer,
                restored_index, restored_plan, pstate, None,
                iteration=0, healthy=False, shm_root=None,
                storage_dir=storage_dir, storage_root=directory)

            self.assertEqual(
                len(restored_optimizer.state_dict()["state"]),
                len(payload["optimizer"]["state"]))
            self.assertEqual(parameter_state_calls, [storage_dir])


class FakeDistributedOptimizer:
    def __init__(self):
        self.saved = None
        self.loaded = None

    def save_parameter_state(self, path):
        with open(path, "w") as handle:
            handle.write("distributed-state")
        self.saved = path

    def load_parameter_state(self, path):
        with open(path) as handle:
            self.loaded = handle.read()


class TestDistributedOptimizerState(unittest.TestCase):
    def test_save_and_load_hooks(self):
        with tempfile.TemporaryDirectory() as directory:
            optimizer = FakeDistributedOptimizer()
            path = save_parameter_state(optimizer, directory)
            self.assertIsNotNone(path)
            self.assertTrue(os.path.exists(path))
            self.assertEqual(optimizer.saved, path)

            restored = FakeDistributedOptimizer()
            self.assertTrue(load_parameter_state(restored, directory))
            self.assertEqual(restored.loaded, "distributed-state")


class TestChunk3ExpertMapping(unittest.TestCase):
    def test_deepspeed_contiguous_local_to_global_mapping(self):
        self.assertEqual(
            local_to_global_expert_indices(8, ep_rank=0, ep_size=2),
            [0, 1, 2, 3])
        self.assertEqual(
            local_to_global_expert_indices(8, ep_rank=1, ep_size=2),
            [4, 5, 6, 7])
        self.assertEqual(ep_local_experts(8, ep_rank=1, ep_size=2),
                         [4, 5, 6, 7])

        module = types.SimpleNamespace(
            num_experts=8, ep_size=2, ep_rank=1)
        self.assertEqual(get_local_expert_indices(module), [4, 5, 6, 7])

    def test_canonical_union_drives_global_expert_load(self):
        model = FakeModel(n_layers=1, n_experts=4)
        index = ModelParamIndex(model)
        selection = {0: [0, 1, 2]}
        loads = []
        owners = []
        for rank in (0, 1, 2, 3):
            pstate = _pstate(dp_rank=rank, dp_size=4,
                             ep_rank=rank % 2, ep_size=2)
            plan = build_sharding_plan(
                index, pstate, selection, strategy="ee_an")
            loads.append(dict(plan.expert_load))
            owners.append(dict(plan.bucket_owner))
        self.assertTrue(all(load == loads[0] for load in loads))
        self.assertTrue(all(owner == owners[0] for owner in owners))
        self.assertNotEqual(loads[0][0], loads[0][1])

    def test_canonical_union_contains_every_ep_rank_selection(self):
        pec = PartialExpertsCheckpointer(
            k=1, strategy="sequential", num_experts=8,
            num_moe_layers=1, k_snapshot=1, ep_rank=0, ep_size=2,
            moe_layer_indices=[0])
        union = canonical_union_selection(pec, checkpoint_idx=0)
        local0 = pec.select_for_all_layers(
            checkpoint_idx=0, rank=0, ep_rank=0)
        local1 = pec.select_for_all_layers(
            checkpoint_idx=0, rank=1, ep_rank=1)
        self.assertEqual(
            set(union[0]), set(local0[0]) | set(local1[0]))
        self.assertTrue(any(eid >= 4 for eid in union[0]))


if __name__ == "__main__":
    unittest.main()
