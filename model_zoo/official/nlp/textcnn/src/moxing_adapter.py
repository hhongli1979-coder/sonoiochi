# Copyright 2021 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

"""Moxing adapter for ModelArts"""

import os
from mindspore.profiler import Profiler
from .config import config

def get_device_id():
    device_id = os.getenv('DEVICE_ID', '0')
    device_id = int(device_id) if device_id is not None else 0
    return device_id


def get_device_num():
    device_num = os.getenv('RANK_SIZE', '1')
    device_num = int(device_num) if device_num is not None else 1
    return device_num


def get_rank_id():
    global_rank_id = os.getenv('RANK_ID', '0')
    global_rank_id = int(global_rank_id.split('-')[-1]) if global_rank_id is not None else 0
    rank_id = get_device_id() + global_rank_id * 8
    return rank_id


def get_job_id():
    job_id = os.getenv('JOB_ID')
    job_id = job_id if job_id != "" else "default"
    return job_id


def sync_dataset(data_url, data_dir):
    """
    Download dataset from remote data url to local data directory
    """
    import moxing as mox
    import time
    sync_lock = "/tmp/copy_sync.lock"
    if get_device_id() % min(get_device_num(), 8) == 0 and not os.path.exists(sync_lock):
        if not os.path.isdir(data_dir):
            os.mkdir(data_dir)
        print("data dir: ", data_dir)
        print("data url: ", data_url)
        mox.file.copy_parallel(data_url, data_dir)
        print("===finish download datasets===")
        try:
            os.mknod(sync_lock)
        except IOError:
            pass
        print("===save flag===")

    while True:
        if os.path.exists(sync_lock):
            break
        time.sleep(1)
    print("Finish download dataset.")


def moxing_wrapper(run_func, pre_process=None, post_process=None):
    """
    Moxing wrapper to download dataset and upload outputs.
    """
    def func():
        # Download data from data_url
        if config.enable_modelarts and config.data_url:
            sync_dataset(config.data_url, config.data_path)

            print("data downloaded: ", os.listdir(config.data_path))
            config.device_num = get_device_num()
            config.device_id = get_device_id()
            if not os.path.exists(config.output_path):
                os.makedirs(config.output_path)
            if pre_process:
                pre_process()

        if config.enable_profiling:
            profiler = Profiler()

        run_func()

        if config.enable_profiling:
            profiler.analyse()

        # Upload data to train_url
        if config.enable_modelarts and config.train_url:
            if post_process:
                post_process()
            import moxing as mox
            print("Start to copy train directory")
            if get_rank_id() % get_device_num() == 0:
                mox.file.copy_parallel(config.output_path, config.train_url)
    return func