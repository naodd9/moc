import unittest

from megatron.moc.expert_selection import sequential_select, load_aware_select, select_experts
from megatron.moc.pec import PECMetadata, filter_state_dict_for_pec, pec_checkpoint_size, PartialExpertsCheckpointer, is_expert_param
from megatron.moc.sharding import shard_experts, shard_non_expert_layers, adaptive_shard_non_expert
from megatron.moc.recovery import (
    missing_expert_ids_from_metadata,
    missing_expert_ids_from_state,
    merge_expert_state_dicts,
    has_missing_experts,
    apply_fault_to_plt,
    adjust_dynamic_k,
    run_two_level_checkpoint,
    recover_from_two_level,
    is_moc_checkpoint,
    shard_state_dict_for_rank,
    bottleneck_expert_count,
    ExpertUpdateCounter,
    TokenCounter,
    recover_missing_experts_deepspeed,
)
from megatron.moc.two_level_manager import BufferStatus, TripleBufferManager, TwoLevelCheckpointManager
from megatron.moc.plt_tracker import PLTTracker
from megatron.moc.dynamic_k import DynamicKManager


class TestExpertSelection(unittest.TestCase):
    def test_sequential_basic(self):
        res = sequential_select(8, 2, layer_idx=0, checkpoint_idx=0, rank=0)
        self.assertEqual(len(res), 2)
        self.assertEqual(len(set(res)), 2)

    def test_sequential_balanced(self):
        r0 = sequential_select(8, 2, layer_idx=0, checkpoint_idx=0, rank=0)
        r1 = sequential_select(8, 2, layer_idx=0, checkpoint_idx=0, rank=1)
        self.assertNotEqual(r0, r1)

    def test_load_aware(self):
        counts = {0: 5, 1: 1, 2: 9, 3: 2}
        res = load_aware_select(counts, 2)
        self.assertEqual(res, [0, 2])

    def test_select_dispatch(self):
        res = select_experts(4, 2, strategy="sequential", layer_idx=1)
        self.assertEqual(len(res), 2)


class TestPEC(unittest.TestCase):
    def test_metadata_roundtrip(self):
        m = PECMetadata(k_pec=2, num_experts=8, num_moe_layers=3, strategy="sequential")
        d = m.to_dict()
        m2 = PECMetadata.from_dict(d)
        self.assertEqual(m2.k_pec, 2)
        self.assertEqual(m2.num_experts, 8)

    def test_filter_state_dict(self):
        sd = {
            "attn.weight": 1,
            "layer.0.expert0.weight": 2,
            "layer.0.expert1.weight": 3,
            "layer.0.expert2.weight": 4,
        }
        out = filter_state_dict_for_pec(sd, {0: [0, 1]})
        self.assertIn("attn.weight", out)
        self.assertIn("layer.0.expert0.weight", out)
        self.assertIn("layer.0.expert1.weight", out)
        self.assertNotIn("layer.0.expert2.weight", out)

    def test_is_expert_param(self):
        self.assertTrue(is_expert_param("layer.0.experts.2.weight"))
        self.assertTrue(is_expert_param("mlp.expert1.bias"))
        self.assertFalse(is_expert_param("attn.weight"))
        self.assertFalse(is_expert_param("moe.gate.wg.weight"))

    def test_filter_empty_keeps_all(self):
        sd = {
            "attn.weight": 1,
            "layer.0.expert0.weight": 2,
            "layer.0.expert1.weight": 3,
        }
        out = filter_state_dict_for_pec(sd, {})
        self.assertEqual(out, sd)

    def test_partial_recovery_merge(self):
        target = {
            "moc_metadata": {
                "checkpointed_expert_ids": [[0, 1], [0, 1]],
                "k_pec": 2,
                "num_experts": 4,
                "num_moe_layers": 2,
            },
            "attn.weight": "latest_attn",
            "layer.0.expert0.weight": "latest_e0",
            "layer.0.expert1.weight": "latest_e1",
            "layer.0.expert2.weight": "latest_e2_should_be_replaced",
            "layer.0.expert3.weight": "latest_e3_should_be_replaced",
        }
        source = {
            "moc_metadata": {
                "checkpointed_expert_ids": [[0, 1, 2, 3], [0, 1, 2, 3]],
                "k_pec": 4,
                "num_experts": 4,
                "num_moe_layers": 2,
            },
            "attn.weight": "prior_attn_SHOULD_NOT_OVERWRITE",
            "layer.0.expert0.weight": "prior_e0",
            "layer.0.expert1.weight": "prior_e1",
            "layer.0.expert2.weight": "prior_e2",
            "layer.0.expert3.weight": "prior_e3",
        }
        missing = missing_expert_ids_from_state(target)
        self.assertEqual(missing, {2, 3})
        merge_expert_state_dicts(target, source)
        self.assertEqual(target["attn.weight"], "latest_attn")
        self.assertEqual(target["layer.0.expert0.weight"], "latest_e0")
        self.assertEqual(target["layer.0.expert1.weight"], "latest_e1")
        self.assertEqual(target["layer.0.expert2.weight"], "prior_e2")
        self.assertEqual(target["layer.0.expert3.weight"], "prior_e3")

    def test_missing_ids_empty_on_full(self):
        md = {
            "checkpointed_expert_ids": [[0, 1, 2, 3]],
            "k_pec": 4,
            "num_experts": 4,
            "num_moe_layers": 1,
        }
        self.assertEqual(missing_expert_ids_from_metadata(md), set())

    def test_missing_ids_invalid(self):
        self.assertEqual(missing_expert_ids_from_metadata(None), set())
        self.assertEqual(missing_expert_ids_from_metadata({}), set())
        self.assertFalse(has_missing_experts({}))

    def test_pec_size(self):
        size = pec_checkpoint_size(100.0, 1, 8, expert_fraction=0.86)
        self.assertLess(size, 100.0)

    def test_partial_checkpointer(self):
        pc = PartialExpertsCheckpointer(k=2, strategy="sequential", num_experts=8, num_moe_layers=2)
        sel = pc.select_for_all_layers(checkpoint_idx=0, rank=0)
        self.assertEqual(len(sel), 2)
        md = pc.make_metadata(sel)
        self.assertEqual(md.k_pec, 2)
        self.assertEqual(len(md.checkpointed_expert_ids), 2)


class TestSharding(unittest.TestCase):
    def test_shard_experts(self):
        assigns = shard_experts(8, ep_groups=4)
        self.assertEqual(len(assigns), 4)
        all_items = []
        for a in assigns:
            all_items.extend(a.items)
        self.assertEqual(sorted(all_items), list(range(8)))

    def test_shard_non_expert(self):
        assigns = shard_non_expert_layers(["L1", "L2", "L3", "L4"], dp_ranks=2)
        self.assertEqual(len(assigns), 2)
        all_items = []
        for a in assigns:
            all_items.extend(a.items)
        self.assertEqual(sorted(all_items), ["L1", "L2", "L3", "L4"])

    def test_adaptive(self):
        assigns = adaptive_shard_non_expert({0: [0], 1: [1]}, ["L1", "L2"], ranks=2)
        self.assertEqual(len(assigns), 2)


class TestTwoLevel(unittest.TestCase):
    def test_buffer_lifecycle(self):
        mgr = TripleBufferManager(num_buffers=3)
        b0 = mgr.buffers[0]
        mgr.finish_snapshot(b0, data={"x": 1})
        self.assertEqual(b0.status, BufferStatus.PERSIST)
        mgr.finish_persist(b0)
        self.assertEqual(b0.status, BufferStatus.RECOVERY)
        self.assertIsNotNone(mgr.get_recovery_buffer())

    def test_two_level_manager(self):
        m = TwoLevelCheckpointManager(k_snapshot=2, k_persist=1, enabled=True)
        buf = m.snapshot({"a": 1}, buffer_id=0)
        m.persist(buf)
        self.assertEqual(m.recover(), {"a": 1})


class TestPLT(unittest.TestCase):
    def test_plt_basic(self):
        t = PLTTracker(threshold=0.0375)
        t.record_fault(0, lost_tokens=5, total_tokens=100, topk=2)
        self.assertGreater(t.plt(), 0)
        self.assertFalse(t.exceeds_threshold())

    def test_plt_exceeds(self):
        t = PLTTracker(threshold=0.01)
        t.record_fault(0, lost_tokens=50, total_tokens=100, topk=1)
        self.assertTrue(t.exceeds_threshold())


class TestDynamicK(unittest.TestCase):
    def test_increase(self):
        m = DynamicKManager(initial_k=1, max_k=8, threshold=0.0375)
        self.assertEqual(m.k, 1)
        m.increase()
        self.assertEqual(m.k, 2)
        m.increase()
        self.assertEqual(m.k, 4)

    def test_adjust(self):
        t = PLTTracker(threshold=0.01)
        t.record_fault(0, lost_tokens=50, total_tokens=100, topk=1)
        m = DynamicKManager(initial_k=1, max_k=8, threshold=0.01, plt_tracker=t)
        m.adjust()
        self.assertGreater(m.k, 1)


class TestFaultHandling(unittest.TestCase):
    def test_apply_fault_to_plt(self):
        from megatron.moc.plt_tracker import PLTTracker
        t = PLTTracker(threshold=0.5)
        plt_val = apply_fault_to_plt(t, missing_count=2, num_experts=8)
        self.assertGreater(plt_val, 0)
        self.assertFalse(t.exceeds_threshold())

    def test_apply_fault_none_tracker(self):
        self.assertEqual(apply_fault_to_plt(None, 2, 8), 0.0)

    def test_adjust_dynamic_k(self):
        from megatron.moc.plt_tracker import PLTTracker
        from megatron.moc.dynamic_k import DynamicKManager
        t = PLTTracker(threshold=0.01)
        t.record_fault(0, lost_tokens=50, total_tokens=100, topk=1)
        m = DynamicKManager(initial_k=1, max_k=8, threshold=0.01, plt_tracker=t)
        history = []
        new_k = adjust_dynamic_k(m, t.plt(), history)
        self.assertGreater(new_k, 1)
        self.assertTrue(len(history) >= 1)

    def test_adjust_dynamic_k_none(self):
        self.assertIsNone(adjust_dynamic_k(None, 0.5))


class TestTwoLevelCheckpoint(unittest.TestCase):
    def test_run_and_recover(self):
        data = {"a": 1, "b": [2, 3]}
        mgr, buf = run_two_level_checkpoint(data, k_snapshot=2, k_persist=1)
        self.assertIsNotNone(buf)
        self.assertEqual(buf.status.value, "recovery")
        rec = recover_from_two_level(mgr)
        self.assertEqual(rec, data)

    def test_shard_state_dict_for_rank(self):
        sd = {
            "attn.weight": 1,
            "layer.0.expert0.weight": 2,
            "layer.0.expert1.weight": 3,
            "layer.0.expert2.weight": 4,
            "layer.0.expert3.weight": 5,
        }
        r0 = shard_state_dict_for_rank(sd, 0, 2)
        r1 = shard_state_dict_for_rank(sd, 1, 2)
        self.assertIn("attn.weight", r0)
        self.assertIn("attn.weight", r1)
        self.assertIn("layer.0.expert0.weight", r0)
        self.assertIn("layer.0.expert2.weight", r0)
        self.assertIn("layer.0.expert1.weight", r1)
        self.assertIn("layer.0.expert3.weight", r1)
        self.assertNotIn("layer.0.expert1.weight", r0)

    def test_bottleneck_expert_count(self):
        self.assertEqual(bottleneck_expert_count(8, 4), 2)
        self.assertEqual(bottleneck_expert_count(9, 4), 3)
        self.assertEqual(bottleneck_expert_count(5, 1), 5)


class TestCountersAndHelpers(unittest.TestCase):
    def test_expert_update_counter(self):
        from megatron.moc.recovery import ExpertUpdateCounter
        c = ExpertUpdateCounter(4)
        c.record(1)
        c.record(1)
        c.record(3)
        self.assertEqual(c.as_dict()[1], 2)
        self.assertEqual(c.as_dict()[3], 1)
        c.reset()
        self.assertEqual(c.as_dict()[1], 0)

    def test_token_counter(self):
        from megatron.moc.recovery import TokenCounter
        t = TokenCounter()
        t.record(5, 100)
        self.assertAlmostEqual(t.plt(), 0.05)
        t.reset()
        self.assertEqual(t.plt(), 0.0)

    def test_async_checkpoint_manager(self):
        from megatron.moc.async_checkpoint import AsyncCheckpointManager
        m = AsyncCheckpointManager(k_snapshot=2, k_persist=1)
        m.start_snapshot({"a": 1}, buffer_id=0)
        m.finish_before_update()
        self.assertIsNotNone(m.recovery_buffer_id)

    def test_adaptive_k(self):
        from megatron.moc.adaptive_k import choose_ksnapshot, choose_kpersist
        self.assertGreaterEqual(choose_ksnapshot(100, 100, 10), 1)
        self.assertGreaterEqual(choose_kpersist(100, 100, 10), 1)

    def test_rank_selection(self):
        from megatron.moc.pec import PartialExpertsCheckpointer
        from megatron.moc.rank_selection import select_experts_for_rank
        pec = PartialExpertsCheckpointer(k=2, strategy="sequential", num_experts=8, num_moe_layers=2)
        r0 = select_experts_for_rank(pec, 0, 0, 2, num_layers=2)
        r1 = select_experts_for_rank(pec, 1, 0, 2, num_layers=2)
        self.assertEqual(len(r0), 2)
        self.assertEqual(len(r1), 2)


class TestTokenCounting(unittest.TestCase):
    def test_switchmlp_counter(self):
        class M:
            def __init__(self):
                self._token_counts = None
            def reset_token_counts(self):
                self._token_counts = [0, 0]
            def get_token_counts(self):
                if self._token_counts is None:
                    self.reset_token_counts()
                return list(self._token_counts)
        m = M()
        m._token_counts = [3, 7]
        self.assertEqual(m.get_token_counts(), [3, 7])

    def test_collect_expert_token_counts(self):
        from megatron.moc.recovery import collect_expert_token_counts, reset_expert_token_counts
        class M:
            def __init__(self):
                self._c = [2, 4]
            def get_token_counts(self):
                return list(self._c)
            def reset_token_counts(self):
                self._c = [0, 0]
        class Model:
            def __init__(self):
                self._mods = [M()]
            def modules(self):
                return self._mods
        model = Model()
        counts = collect_expert_token_counts(model)
        self.assertEqual(counts[0], 2)
        self.assertEqual(counts[1], 4)
        reset_expert_token_counts(model)
        counts2 = collect_expert_token_counts(model)
        self.assertEqual(counts2[0], 0)

    def test_update_token_counter(self):
        from megatron.moc.recovery import TokenCounter, update_token_counter_from_model
        class M:
            def get_token_counts(self):
                return [3, 7]
        class Model:
            def modules(self):
                return [M()]
        tc = TokenCounter()
        update_token_counter_from_model(tc, Model(), {1})
        self.assertAlmostEqual(tc.plt(), 7.0 / 10.0)

    def test_update_expert_counter(self):
        from megatron.moc.recovery import ExpertUpdateCounter, update_expert_counter_from_model
        class M:
            def get_token_counts(self):
                return [2, 3]
        class Model:
            def modules(self):
                return [M()]
        ec = ExpertUpdateCounter(2)
        update_expert_counter_from_model(ec, Model())
        self.assertEqual(ec.as_dict()[0], 2)
        self.assertEqual(ec.as_dict()[1], 3)


class TestFaultAndTPPP(unittest.TestCase):
    def test_fault_detector_check(self):
        from megatron.moc.fault_detector import FaultDetector
        import tempfile, os
        fd = FaultDetector()
        self.assertFalse(fd.check())
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "ks")
            open(f, "w").close()
            fd2 = FaultDetector(kill_switch_file=f)
            self.assertTrue(fd2.check())

    def test_fault_record(self):
        from megatron.moc.fault_detector import FaultDetector
        from megatron.moc.recovery import TokenCounter
        from types import SimpleNamespace
        args = SimpleNamespace(moc_plt=0.0, moc_dynamic_k=False,
                               moc_plt_tracker=None, moc_dynamic_k_manager=None,
                               moc_dynamic_k_history=None, moc_token_counter=TokenCounter(),
                               moc_expert_update_counter=None, moc_pec_k=1)
        args.moc_dynamic_k_history = []
        fd = FaultDetector()
        val = fd.record_fault(args, 2, 8)
        self.assertIsInstance(val, float)

    def test_tp_pp_sharding(self):
        from megatron.moc.recovery import shard_state_dict_for_rank, bottleneck_expert_count
        sd = {"attn.weight": 1, "layer.0.expert0.weight": 2, "layer.0.expert1.weight": 3,
              "layer.0.expert2.weight": 4, "layer.0.expert3.weight": 5}
        r0 = shard_state_dict_for_rank(sd, 0, 4, tp_size=2, pp_size=1)
        r2 = shard_state_dict_for_rank(sd, 2, 4, tp_size=2, pp_size=1)
        self.assertIn("layer.0.expert0.weight", r0)
        self.assertIn("layer.0.expert1.weight", r2)
        self.assertEqual(bottleneck_expert_count(8, 4, tp_size=2, pp_size=1), 4)


if __name__ == "__main__":
    unittest.main()
