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
import glob
import pytest
import json
import mindspore.context as context
import tempfile
import time

from mindspore import JitConfig, Tensor, nn
from mindspore.ops import operations as P
from pathlib import Path
from dump_test_utils import generate_dump_json


def check_kernel_args_dump(dump_file_path):
    output_name = "MatMul.*.json"
    output_path = glob.glob(os.path.join(dump_file_path, output_name))[0]
    real_path = os.path.realpath(output_path)
    with open(real_path, 'r') as f:
        net_args = json.load(f)
    assert net_args.get("transponse_a") == "True"
    assert net_args.get("transponse_b") == "False"


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_e2e_dump_save_kernel_args_true():
    """
    Feature: kbyk dump support kernel args.
    Description: Test kbyk dump kernel args on device.
    Expectation: dump real kernel args.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    test_dir = tempfile.TemporaryDirectory(suffix="save_kernel_args")

    path = Path(test_dir.name)
    dump_path = str(path / "dump_data")
    dump_config_path = str(path / "config.json")

    generate_dump_json(dump_path, dump_config_path, "test_e2e_dump_save_kernel_args_true", "Net")
    os.environ['MINDSPORE_DUMP_CONFIG'] = dump_config_path
    try:
        class Net(nn.Cell):
            def __init__(self, transponse_a=False, transponse_b=False):
                self.matmul = P.MatMul(transponse_a, transponse_b)

            def construct(self, x, y):
                return self.matmul(x, y)

        jit_config = JitConfig(jit_level="O1")
        net = Net(transponse_a=True)
        net.set_jit_config(jit_config)
        x = Tensor([1., 2., 3.])
        y = Tensor([2., 2., -10.])
        _ = net(x, y)
        time.sleep(2)
        check_kernel_args_dump(path / "dump_data" / "rank_0" / "Net" / "0" / "0")
    finally:
        del os.environ['MINDSPORE_DUMP_CONFIG']
