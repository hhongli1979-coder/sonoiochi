import os
import tempfile

from profiler_check import MSProfilerChecker, get_directory_from_check_dir


def test_func_profiler_cluster_pipeline_parallel_file_check_01():
    with tempfile.TemporaryDirectory() as tmpdir:
        data_dir = ""
        ret = os.system(f"msrun --worker_num=4 --local_worker_num=4 --join=True --log_dir={tmpdir} python run_resnet_with_cluster_pipeline_parallel.py --data_dir {data_dir}")
        assert ret == 0
        directory = get_directory_from_check_dir(os.path.join(tmpdir, "data"))
        check_dir_num = len(directory)
        for i in range(check_dir_num):
            prof_config = {
                "profiler_memory": True,
                "profile_level": 2,
                "hbm": True,
                "pcie": True, 
                "add_metadata": True,
                "output_path": os.path.join(tmpdir, "data", directory[i]),
            }
            profiler_check = MSProfilerChecker(prof_config, 1)
            profiler_check()
