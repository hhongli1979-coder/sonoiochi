# Copyright 2020 Huawei Technologies Co., Ltd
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
"""Providing multi process compile with json"""
import json
import math
import os
import subprocess
import sys
from multiprocessing import Pool, cpu_count


def _compile_task(*json_strs):
    """
    compile func called in single process

    Parameters:
        json_strs: list. List contains multiple kernel infos, suitable for json compile api.
    """
    ENV_AKG_PYTHONPATH = os.environ.get("AKG_PYTHONPATH")
    if ENV_AKG_PYTHONPATH is None:
        raise ValueError("Environment variable AKG_PYTHONPATH is not set")
    ENV_PYTHONPATH = os.environ.get("PYTHONPATH")
    if ENV_PYTHONPATH is None:
        raise ValueError("Environment variable PYTHONPATH is not set")
    WHOLE_PYTHONPATH = ENV_AKG_PYTHONPATH + ":" + ENV_PYTHONPATH
    KCAIR_LD_LIBRARY_PATH = os.environ.get("KCAIR_LD_LIBRARY_PATH")
    if KCAIR_LD_LIBRARY_PATH is None:
        raise ValueError("Environment variable KCAIR_LD_LIBRARY_PATH is not set")
    WHOLE_PATH = os.environ.get("PATH")
    RUNTIME_MODE = os.getenv("RUNTIME_MODE", 'air_cloud')
    MS_AKG_DUMP_IR = os.getenv("MS_AKG_DUMP_IR", 'off')
    MS_AKG_DUMP_CCE = os.getenv("MS_AKG_DUMP_CCE", 'off')

    akg_compiler = os.path.join(os.path.split(os.path.realpath(__file__))[0], "tbe_compiler", "akg_compiler.py")
    akg_env = {"PYTHONPATH": WHOLE_PYTHONPATH, "LD_LIBRARY_PATH": KCAIR_LD_LIBRARY_PATH, "PATH": WHOLE_PATH,
               "RUNTIME_MODE": RUNTIME_MODE, "MS_AKG_DUMP_IR": MS_AKG_DUMP_IR, "MS_AKG_DUMP_CCE": MS_AKG_DUMP_CCE}
    for json_str in json_strs:
        res = subprocess.run([sys.executable, akg_compiler, json_str], text=True, env=akg_env)
        if res.returncode != 0:
            raise ValueError("Failed, args: {}!".format(json_str))


def compile_akg_kernel_parallel(jsons_info, process, waitime):
    """
    compile kernel use multi processes

    Parameters:
        jsons_info: list. list contain kernel info(task id and json str)
        process: int. processes num
        waittime: int. max time the function blocked

    Returns:
        True for all compile success, False for some failed.
    """
    if not isinstance(jsons_info, list):
        raise ValueError("jsons_info must be a list")
    if not isinstance(process, int):
        raise ValueError("process must be a num")
    if not isinstance(waitime, int):
        raise ValueError("waittime must be a num")

    if process == 0 and jsons_info:
        process = 1

    cpu_proc_num = cpu_count()
    max_proc_num = 16
    process = min([cpu_proc_num, max_proc_num, process])

    args = [[] for _ in range(process)]
    for p, ji in enumerate(jsons_info):
        args[p % process].append(ji)

    with Pool(processes=process) as pool:
        res = pool.starmap_async(_compile_task, args)
        res.get(timeout=waitime)
    return True
