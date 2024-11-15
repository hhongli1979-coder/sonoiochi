# Copyright 2024 Huawei Technologies Co., Ltd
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
import pytest
import mindspore as ms
import mindspore.nn as nn
from mindspore.train.serialization import append_tensor


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_append_tensor():
    """
    Feature: Append a tensor for a safetensor file
    Description: test append tensor
    Expectation: success
    """
    net = nn.Dense(2, 2)
    ckpt_path = "checkpoint_1.safetensors"
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
        print(f"已经删除:{ckpt_path}")
    ms.save_checkpoint(net.parameters_dict(), ckpt_path, format="safetensors")
    # 还有一个文件权限的小问题
    data_to_append = [1, 2, 3]
    append_tensor(ckpt_path, data_to_append, dtype="F32")
    ms.load_checkpoint(ckpt_path, format="safetensors")
    # clean_up
    os.remove(ckpt_path)
