# Copyright 2023 Huawei Technologies Co., Ltd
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

import os
import mindspore as ms
from mindspore.mint.distributed import init_process_group, destroy_process_group, get_world_size, get_rank
from mindspore.communication.management import create_group, GlobalComm

def test_init_process_group_fail_case1():
    """
    Feature: simulation level.
    Description: test init_process_group in fail case when set simulation level 0.
    Expectation: return ValueError exception.
    """
    os.environ["MS_SIMULATION_LEVEL"] = "0"
    os.environ["RANK_SIZE"] = "8"
    os.environ["RANK_ID"] = "7"
    a = 0
    ms.set_context(device_target="Ascend", mode=ms.GRAPH_MODE)
    try:
        GlobalComm.CHECK_ENVS = True
        init_process_group(backend="ll")
        GlobalComm.CHECK_ENVS = False
    except ValueError:
        a = 1
    assert a == 1
    os.environ["MS_SIMULATION_LEVEL"] = ""

def test_init_process_group_fail_case2():
    """
    Feature: simulation level.
    Description: test init_process_group in fail case when set simulation level 0.
    Expectation: return ValueError exception.
    """
    os.environ["MS_SIMULATION_LEVEL"] = "0"
    os.environ["RANK_SIZE"] = "8"
    os.environ["RANK_ID"] = "7"
    a = 0
    ms.set_context(device_target="Ascend", mode=ms.GRAPH_MODE)
    try:
        GlobalComm.CHECK_ENVS = True
        init_process_group(backend="hccl", world_size=1)
        GlobalComm.CHECK_ENVS = False
    except ValueError:
        a = 1
    assert a == 1
    os.environ["MS_SIMULATION_LEVEL"] = ""

def test_init_process_group_and_get_rank():
    """
    Feature: simulation level.
    Description: get rank id default when set simulation level 0.
    Expectation: return env rank id.
    """
    os.environ["MS_SIMULATION_LEVEL"] = "0"
    os.environ["RANK_SIZE"] = "8"
    os.environ["RANK_ID"] = "7"
    ms.set_context(device_target="Ascend", mode=ms.GRAPH_MODE)
    GlobalComm.CHECK_ENVS = True
    init_process_group("hccl")
    GlobalComm.CHECK_ENVS = False
    ret = get_rank()
    assert ret == 7
    os.environ["MS_SIMULATION_LEVEL"] = ""

def test_destroy_process_group():
    """
    Feature: simulation level.
    Description: destroy group when set simulation level 0.
    Expectation: no exception.
    """
    os.environ["MS_SIMULATION_LEVEL"] = "0"
    os.environ["RANK_SIZE"] = "32"
    os.environ["RANK_ID"] = "7"
    ms.set_context(device_target="Ascend", mode=ms.GRAPH_MODE)
    GlobalComm.CHECK_ENVS = True
    init_process_group()
    GlobalComm.CHECK_ENVS = False
    group = "g8-01234567"
    rank_ids = [i for i in range(8)]
    create_group(group, rank_ids)
    destroy_process_group(group)
    destroy_process_group()
    os.environ["MS_SIMULATION_LEVEL"] = ""

def test_get_world_size():
    """
    Feature: simulation level.
    Description: run graph when set simulation level 1.
    Expectation: no exception.
    """
    os.environ["MS_SIMULATION_LEVEL"] = "1"
    os.environ["RANK_SIZE"] = "32"
    os.environ["RANK_ID"] = "1"
    ms.set_context(device_target="Ascend", mode=ms.GRAPH_MODE)
    GlobalComm.CHECK_ENVS = True
    init_process_group()
    GlobalComm.CHECK_ENVS = False
    size = get_world_size()
    assert size == 32
    os.environ["MS_SIMULATION_LEVEL"] = ""
