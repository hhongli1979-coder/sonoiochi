# Copyright 2025 Huawei Technologies Co., Ltd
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
import os
import shutil
import mindspore.context as context
from mindspore.communication.management import init, get_comm_name
from mindspore.communication._comm_helper import _get_group_map
from mindspore.context import ParallelMode
from mindspore._c_expression import _rebuild_world_group, _rebuild_sub_group, _finalize_comm


def rebuild_hccl_interface():
    """
    Feature: test hcom destroy and rebuild.
    Description: test graceful exit, save ckpt after exit training process.
    Expectation: none.
    """
    # init
    os.environ["MS_DEV_RUNTIME_CONF"] = "async_init_comm:False"
    os.environ["MS_ENABLE_RECOVERY"] = "1"
    device_num = 8
    group_name = "hccl_world_group"
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", ascend_config={"hccl_watchdog": False})
    context.set_auto_parallel_context(parallel_mode=ParallelMode.AUTO_PARALLEL, device_num=device_num)
    init()
    print("==INIT OK==")
    group_map = _get_group_map()
    assert len(group_map) == 1
    assert group_name in group_map.keys()
    inner_name = get_comm_name(group_name)

    print(f"===={group_map.keys()}={inner_name}=")

    # destroy hcom
    _finalize_comm()
    # rebuild group
    _rebuild_world_group()
    _rebuild_sub_group()
    # assert inner name had changed
    new_inner_name = get_comm_name(group_name)
    print(f"==group_name::{group_name}, new_inner_name::{new_inner_name}=")

    assert inner_name != new_inner_name

    logs = os.path.join(os.getcwd(), "/cache_logs")
    if os.path.exists(logs):
        shutil.rmtree(logs)


rebuild_hccl_interface()
