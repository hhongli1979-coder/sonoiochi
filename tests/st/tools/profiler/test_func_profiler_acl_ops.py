import os
import tempfile

from profiler_check import MSProfilerChecker


def test_func_profiler_env_acl_unique_ops_01():
    with tempfile.TemporaryDirectory() as tmpdir:
        ret = os.system(f"python ./run_net_with_dynamic_getnext_pipeline.py --output_path {tmpdir}")
        assert ret == 0
        prof_config = {"output_path": tmpdir, "profiler_memory": True, "profiler_level":2, "l2_cache":True, "hbm":True, "pcie":True}
        prof_check = MSProfilerChecker(prof_config, 1)
        prof_check()
