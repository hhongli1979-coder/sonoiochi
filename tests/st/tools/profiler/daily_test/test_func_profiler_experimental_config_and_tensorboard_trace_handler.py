import os
import tempfile

from profiler_check import MSProfilerChecker, get_directory_from_check_dir

def test_func_profiler_exper_cfg_set_level1_export_type_text_db_default_schedule():
    with tempfile.TemporaryDirectory() as tmpdir:
        data_dir = ""
        ret = os.system(f"msrun --worker_num=4 --local_worker_num=4 --join=True --log_dir={tmpdir} python run_resnet_with_exper_tensorboard.py --data_dir {data_dir}")
        assert ret == 0
        directory = get_directory_from_check_dir(os.path.join(tmpdir, "data_prof"))
        check_dir_num = len(directory)
        for i in range(check_dir_num):
            prof_config = {
                "profiler_memory": True,
                "profile_level": 1,
                "export_type": "dbtext",
                "pynative_step": True,
                "aicore_metrics": "L2Cache",
                "output_path": os.path.join(directory[i]),
            }
            profiler_check = MSProfilerChecker(prof_config, 1, check_step_id=[0], repeat=1, step_numbers=["step0"], active=1)
            profiler_check()


def test_func_profiler_model_train_callback_exper_cfg_get_level0_add_metadata():
    with tempfile.TemporaryDirectory() as tmpdir:
        data_dir = ""
        ret = os.system(f"msrun --worker_num=4 --local_worker_num=4 --join=True --log_dir={tmpdir} python run_resnet_with_callback.py --data_dir {data_dir}")
        assert ret == 0
        directory = get_directory_from_check_dir(os.path.join(tmpdir, "data_prof"))
        check_dir_num = len(directory)
        for i in range(check_dir_num):
            prof_config = {
                "profiler_memory": True,
                "profile_level": 0,
                "add_metadata": True,
                "with_stack_not_normal": True,
                "pynative_step": True,
                "output_path": os.path.join(directory[i]),
            }
            profiler_check = MSProfilerChecker(prof_config, 1, check_step_id=[1, 2], repeat=1, step_numbers=["step1", "step2"], active=2)
            profiler_check()
