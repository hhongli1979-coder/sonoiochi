import os
import unittest

from mindspore.profiler.common.constant import (
    ProfilerLevel,
    ProfilerActivity,
    AicoreMetrics,
)
from mindspore.profiler.common.profiler_context import ProfilerContext


class TestProfilerContext(unittest.TestCase):
    """Test the profiler context."""

    def setUp(self):
        ProfilerContext.instance = None

    def tearDown(self):
        ProfilerContext.instance = None

    def test_profiler_context_valid_kwargs(self):
        valid_kwargs = {
            "output_path": "./profiler_data",
            "profiler_level": ProfilerLevel.Level0,
            "activities": [ProfilerActivity.CPU],
            "profile_memory": False,
            "parallel_strategy": False,
            "start_profile": True,
            "aicore_metrics": AicoreMetrics.PipeUtilization,
            "l2_cache": False,
            "hbm_ddr": False,
            "pcie": False,
            "sync_enable": True,
            "data_process": False,
            "with_stack": False,
            "data_simplification": True,
        }
        profiler_context = ProfilerContext(**valid_kwargs)

        self.assertEqual(profiler_context.output_path, valid_kwargs["output_path"])
        self.assertEqual(
            profiler_context.profiler_level, valid_kwargs["profiler_level"]
        )
        self.assertEqual(profiler_context.activities, valid_kwargs["activities"])
        self.assertEqual(
            profiler_context.profile_memory, valid_kwargs["profile_memory"]
        )
        self.assertEqual(
            profiler_context.parallel_strategy, valid_kwargs["parallel_strategy"]
        )
        self.assertEqual(profiler_context.start_profile, valid_kwargs["start_profile"])
        self.assertEqual(
            profiler_context.aicore_metrics, valid_kwargs["aicore_metrics"]
        )
        self.assertEqual(profiler_context.l2_cache, valid_kwargs["l2_cache"])
        self.assertEqual(profiler_context.hbm_ddr, valid_kwargs["hbm_ddr"])
        self.assertEqual(profiler_context.pcie, valid_kwargs["pcie"])
        self.assertEqual(profiler_context.sync_enable, valid_kwargs["sync_enable"])
        self.assertEqual(profiler_context.data_process, valid_kwargs["data_process"])
        self.assertEqual(profiler_context.with_stack, valid_kwargs["with_stack"])
        self.assertEqual(
            profiler_context.data_simplification, valid_kwargs["data_simplification"]
        )

    def test_profiler_context_invalid_kwargs(self):
        invalid_kwargs = {
            "output_path": 1,
            "profiler_level": "O0",
            "activities": "x",
            "profile_memory": 1,
            "parallel_strategy": 1,
            "start_profile": 1,
            "aicore_metrics": "x",
            "l2_cache": 1,
            "hbm_ddr": 1,
            "pcie": 1,
            "sync_enable": 1,
            "data_process": 1,
            "with_stack": 1,
            "data_simplification": 1,
        }

        profiler_context = ProfilerContext(**invalid_kwargs)
        self.assertEqual(profiler_context.output_path, "./data")
        self.assertEqual(profiler_context.profiler_level, ProfilerLevel.Level0)
        self.assertEqual(
            profiler_context.activities,
            [ProfilerActivity.CPU, ProfilerActivity.NPU],
        )
        self.assertEqual(profiler_context.profile_memory, False)
        self.assertEqual(profiler_context.parallel_strategy, False)
        self.assertEqual(profiler_context.start_profile, True)
        self.assertEqual(profiler_context.aicore_metrics, AicoreMetrics.AiCoreNone)
        self.assertEqual(profiler_context.l2_cache, False)
        self.assertEqual(profiler_context.hbm_ddr, False)
        self.assertEqual(profiler_context.pcie, False)
        self.assertEqual(profiler_context.sync_enable, True)
        self.assertEqual(profiler_context.data_process, False)
        self.assertEqual(profiler_context.with_stack, False)
        self.assertEqual(profiler_context.data_simplification, True)

    def test_profiler_context_profiler_output_path(self):
        output_path = "./data"
        ascend_ms_dir = "xxx_ascend_ms"
        msprof_profile_path = "PROF_XXX"
        profiler_context = ProfilerContext()
        self.assertEqual(profiler_context.output_path, output_path)

        profiler_context.ascend_ms_dir = ascend_ms_dir
        self.assertEqual(
            profiler_context.ascend_ms_dir, os.path.join(output_path, ascend_ms_dir)
        )
        self.assertEqual(
            profiler_context.framework_path,
            os.path.join(output_path, ascend_ms_dir, "FRAMEWORK"),
        )

        profiler_context.msprof_profile_path = os.path.join(
            output_path, ascend_ms_dir, msprof_profile_path
        )
        self.assertEqual(
            profiler_context.msprof_profile_path,
            os.path.join(output_path, ascend_ms_dir, msprof_profile_path),
        )
        self.assertEqual(
            profiler_context.msprof_profile_host_path,
            os.path.join(output_path, ascend_ms_dir, msprof_profile_path, "host"),
        )
        self.assertEqual(
            profiler_context.msprof_profile_device_path,
            os.path.join(output_path, ascend_ms_dir, msprof_profile_path, "device_0"),
        )
        self.assertEqual(
            profiler_context.msprof_profile_log_path,
            os.path.join(
                output_path,
                ascend_ms_dir,
                msprof_profile_path,
                "mindstudio_profiler_log",
            ),
        )
        self.assertEqual(
            profiler_context.msprof_profile_output_path,
            os.path.join(
                output_path,
                ascend_ms_dir,
                msprof_profile_path,
                "mindstudio_profiler_output",
            ),
        )

    def test_profiler_context_profiler_output_path_getattr_error_before_set(self):
        test_cases = [
            "msprof_profile_path",
            "msprof_profile_host_path",
            "msprof_profile_device_path",
            "msprof_profile_log_path",
            "msprof_profile_output_path",
        ]
        profiler_context = ProfilerContext()
        with self.assertRaises(ValueError):
            for test_case in test_cases:
                getattr(profiler_context, test_case)

    def test_profiler_context_npu_profiler_params_and_original_params(self):
        profiler_context = ProfilerContext(
            output_path="./profiler_data",
            profiler_level=ProfilerLevel.Level1,
            activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
            profile_memory=True,
            parallel_strategy=True,
            start_profile=True,
            aicore_metrics=AicoreMetrics.PipeUtilization,
            l2_cache=True,
            hbm_ddr=True,
            pcie=True,
            sync_enable=True,
            data_process=True,
            with_stack=True,
            data_simplification=True,
        )
        self.assertEqual(
            profiler_context.npu_profiler_params,
            {
                "output": "./profiler_data",
                "training_trace": "on",
                "aic_metrics": "PipeUtilization",
                "profile_memory": "on",
                "l2_cache": "on",
                "hbm_ddr": "on",
                "pcie": "on",
                "parallel_strategy": "on",
                "profiler_level": "Level1",
                "with_stack": "on",
            },
        )
        self.assertEqual(
            profiler_context.original_params,
            {
                "output_path": "./profiler_data",
                "profiler_level": "Level1",
                "activities": ["CPU", "NPU"],
                "aicore_metrics": "PipeUtilization",
                "with_stack": True,
                "profile_memory": True,
                "data_process": True,
                "parallel_strategy": True,
                "start_profile": True,
                "l2_cache": True,
                "hbm_ddr": True,
                "pcie": True,
                "sync_enable": True,
                "data_simplification": True,
            },
        )
