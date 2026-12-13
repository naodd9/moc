"""Integration and launch-contract tests for MoC-System.

The Chunk 4 CPU tests exercise two real gloo ranks with rank-local ZeRO-3
shards and the MoC recovery code.  Tests that need the actual DeepSpeed MoE
engine remain gated: DeepSpeed 0.16.4 still rejects MoE + Stage 3 before the
engine starts, so those tests are kept visible and skip with that blocker.
"""

import contextlib
import copy
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import torch
    import deepspeed  # noqa: F401
    _DS_AVAILABLE = True
except Exception:
    _DS_AVAILABLE = False


class TestChunk4LaunchConfiguration(unittest.TestCase):
    def test_legacy_zero2_config_is_marked_deprecated(self):
        path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.abspath(__file__))))),
            "ds_config_moc_zero2.json",
        )
        with open(path) as handle:
            config = json.load(handle)
        self.assertEqual(config.get("_moc_status"), "deprecated")
        self.assertIn("ZeRO-2", config.get("_moc_deprecation_warning", ""))

    @unittest.skipUnless(shutil.which("jq"), "jq is required by launch scripts")
    def test_run_manifest_records_effective_parallelism(self):
        repo = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))))
        helper = os.path.join(repo, "tools", "write_run_manifest.sh")
        with tempfile.TemporaryDirectory() as root:
            output = os.path.join(root, "run_manifest.json")
            config = os.path.join(root, "ds.json")
            with open(config, "w") as handle:
                json.dump({"zero_optimization": {"stage": 3}}, handle)
            subprocess.check_call([
                "bash", helper, output, "test", "run-1", "3",
                "4", "2", "1", "1", "4", "true", config, "disabled",
            ])
            with open(output) as handle:
                manifest = json.load(handle)
        self.assertEqual(manifest["effective"]["zero_stage"], 3)
        self.assertEqual(manifest["effective"]["world_size"], 4)
        self.assertEqual(manifest["effective"]["dp_size"], 4)
        self.assertEqual(manifest["effective"]["ep_size"], 2)
        self.assertEqual(manifest["effective"]["tp_size"], 1)
        self.assertEqual(manifest["effective"]["pp_size"], 1)
        self.assertEqual(manifest["effective"]["pipeline_engine"], "disabled")

    def test_legacy_zero2_config_emits_warning(self):
        repo = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))))
        import train

        with tempfile.TemporaryDirectory() as root:
            config = os.path.join(root, "ds_config_moc_zero2.json")
            shutil.copy(
                os.path.join(repo, "ds_config_moc_zero2.json"), config)
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                train._prepare_ds_config(
                    config, Path(root), 1, 1, 1, None, False)
        self.assertIn("deprecated", stderr.getvalue().lower())
        self.assertIn("ZeRO-2", stderr.getvalue())

    def test_moe_ep_size_one_forces_non_pipeline_engine(self):
        repo = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))))
        import train

        args = SimpleNamespace(
            deepspeed=True, n_embd=8, n_head=2, n_layer=1, n_positions=64,
            seq_length=64, num_experts=[4], n_inner=None, expert_ffn=16,
            dense_ffn=16, pp_size=1, tp_size=1, ep_size=1,
            steps_per_run=2, epochs=1, moe_top_k=1, moe_every_n=1,
            aux_loss_weight=0.01, capacity_factor=1.0,
            activation_function="gelu", lr=5e-4, base_freq=2,
            resume_from=None, moc_enable=False, moc_shard=False,
            moc_sharding_strategy=None, moc_ksnapshot=None,
            moc_kpersist=None, moc_pec_k=None, moc_two_level=False,
            moc_async=False, moc_adaptive_k=False, moc_selection=None,
            moc_plt_threshold=None, moc_layer_sizes=None,
            moc_shm_root=None, moc_node_id=None, moc_failed_nodes=None,
            model_path=None, exp_name="test",
        )
        native = train._build_native_args(
            args, [], {"optimizer": {"params": {}}}, 2, None,
            None, None, os.path.join(repo, "checkpoints"),
            "runtime.json", 1, 1, 4,
        )
        self.assertIn("--no-pipeline-parallel", native)


@unittest.skipUnless(_DS_AVAILABLE, "torch/DeepSpeed environment required")
class TestChunk4MultiRankCoverage(unittest.TestCase):
    def test_two_rank_ep_expert_partitioning_and_mapping(self):
        from megatron.moc.tests.test_zero3 import _run_two_rank
        results = _run_two_rank("mapping")
        self.assertEqual(results[0]["local_ids"], [0, 1])
        self.assertEqual(results[1]["local_ids"], [2, 3])
        self.assertTrue(results[0]["saved_ids"])
        self.assertTrue(results[1]["saved_ids"])

    def test_zero3_optimizer_pec_save_mutate_load_round_trip(self):
        from megatron.moc.optimizer_state import filter_optimizer_state_dict
        from megatron.moc.param_index import ModelParamIndex
        from megatron.moc.tests.test_zero3 import _FakeGPT

        model = _FakeGPT()
        index = ModelParamIndex(model)
        inner = torch.optim.Adam(model.parameters(), lr=1e-3)
        sum(param.sum() for param in model.parameters()).backward()
        inner.step()

        class DeepSpeedZeroOptimizer_Stage3:
            def state_dict(self):
                return inner.state_dict()

            def load_state_dict(self, state):
                inner.load_state_dict(state)

        saved, dropped = filter_optimizer_state_dict(
            DeepSpeedZeroOptimizer_Stage3(), model, index, {0: [0]})
        self.assertEqual(dropped, 0)
        saved = copy.deepcopy(saved)
        expected = copy.deepcopy(saved["state"])
        for state in inner.state_dict()["state"].values():
            for value in state.values():
                if torch.is_tensor(value):
                    value.fill_(99.0)
        DeepSpeedZeroOptimizer_Stage3().load_state_dict(saved)
        restored = inner.state_dict()["state"]
        for key, fields in expected.items():
            for field, value in fields.items():
                if torch.is_tensor(value):
                    self.assertTrue(torch.equal(restored[key][field], value))

    def test_multi_rank_moe_zero3_fault_recovery_both_expert_sets(self):
        from megatron.moc.tests.test_zero3 import _run_two_rank
        results = _run_two_rank("recovery")
        current = set()
        recovered = set()
        for result in results.values():
            current.update(result["current_ids"])
            recovered.update(result["filled_ids"])
        self.assertEqual(current, {1, 2})
        self.assertEqual(recovered, {0, 3})
        self.assertEqual(current | recovered, {0, 1, 2, 3})


@unittest.skipUnless(
    os.environ.get("MOC_RUN_MOE_ZERO3_TESTS") == "1",
    "requires MOC_RUN_MOE_ZERO3_TESTS=1 and a DeepSpeed build with "
    "expert-aware ZeRO-3",
)
class TestDeepSpeedMoEZero3Gated(unittest.TestCase):
    def test_real_moe_zero3_pec_fault_recovery(self):
        from megatron.moc.zero3 import deepspeed_moe_stage3_supported
        if not deepspeed_moe_stage3_supported():
            self.skipTest(
                "blocked on DeepSpeed: installed engine still asserts "
                "'MoE not supported with Stage 3'; keep this test visible "
                "for the upgrade")
        self.skipTest(
            "launch harness requires an external multi-GPU DeepSpeed "
            "training process")


@unittest.skipUnless(_DS_AVAILABLE, "DeepSpeed/multi-GPU environment required")
class TestMoCIntegration(unittest.TestCase):
    def test_full_checkpoint_baseline(self):
        self.skipTest("requires distributed checkpoint save/load")

    def test_pec_checkpoint_save_load(self):
        self.skipTest("requires distributed checkpoint save/load")

    def test_recovery_from_simulated_fault(self):
        self.skipTest("requires distributed checkpoint save/load")

    def test_multi_rank_sharded_consistency(self):
        self.skipTest("requires multi-GPU environment")

    def test_two_level_recovery(self):
        self.skipTest("requires multi-GPU environment")


@unittest.skipUnless(_DS_AVAILABLE, "DeepSpeed/multi-GPU environment required")
class TestMoCPerformanceAccuracy(unittest.TestCase):
    def test_checkpoint_size_reduction(self):
        self.skipTest("requires benchmark harness")

    def test_bottleneck_rank_workload(self):
        self.skipTest("requires multi-GPU environment")

    def test_snapshot_persist_overlap(self):
        self.skipTest("requires timing harness")

    def test_end_to_end_iteration_time(self):
        self.skipTest("requires benchmark harness")

    def test_validation_loss_after_recovery(self):
        self.skipTest("requires training run")

    def test_downstream_accuracy(self):
        self.skipTest("requires evaluation harness")

    def test_plt_threshold(self):
        self.skipTest("requires fault injection")


if __name__ == "__main__":
    unittest.main()