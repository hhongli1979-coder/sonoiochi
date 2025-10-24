import os
import tempfile

from profiler_check import MSProfilerChecker, get_directory_from_check_dir

def test_func_profiler_with_schedule_on_trace_ready_use_default_repeat():
    with tempfile.TemporaryDirectory() as tmpdir:
        data_dir = ""
        ret = os.system(f"msrun --worker_num=4 --local_worker_num=4 --join=True --log_dir={tmpdir} python run_resnet_with_schedule_on_trace_ready.py --data_dir {}")
        assert ret == 0
        directory = get_directory_from_check_dir(os.path.join(tmpdir, "data"))
        check_dir_num = len(directory)
        for i in range(check_dir_num):
            prof_config = {
                "profiler_memory": True,
                "profile_level": 1,
                "pynative_step": True,
                "output_path": os.path.join(directory[i]),
            }
            profiler_check = MSProfilerChecker(prof_config, 1, check_step_id=[2, 3])
            profiler_check()
