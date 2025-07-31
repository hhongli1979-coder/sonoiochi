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
import shutil
import subprocess
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_fuse():
    """
    Feature: test dvm op fusion precision
    Description: pynative mode
    Expectation: the result match with the expected result
    """
    os.environ["MS_DEV_LAZY_FUSION_FLAGS"] = "--opt_level=1 --dump_as_text"
    cur_path = os.path.split(os.path.realpath(__file__))[0]
    ret = os.system("pytest -s {}/dvm_pynative.py::test_fuse".format(cur_path))
    os.environ.pop("MS_DEV_LAZY_FUSION_FLAGS")
    assert ret == 0


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='unessential')
def test_op():
    """
    Feature: test dvm op precision
    Description: pynative mode
    Expectation: the result match with the expected result
    """

    def _delete_output_dir():
        if os.path.isdir(output_data):
            shutil.rmtree(output_data)

    output_data = "./output_data"
    _delete_output_dir()
    os.makedirs(output_data)

    non_default_ops = ["Dense", "MatMul", "MatMulExt", "BatchMatMul", "BatchMatMulExt"]
    dvm_env = 'MS_DEV_LAZY_FUSION_FLAGS="--opt_level=1 --enable_ops={}"'.format(",".join(non_default_ops))
    commands = [
        "pytest -s dvm_op_pynative.py",
        "{} pytest -s dvm_op_pynative.py".format(dvm_env)
    ]
    for command in commands:
        try:
            subprocess.run(command, shell=True, check=True, text=True)
        except Exception as e:
            _delete_output_dir()
            raise e
    _delete_output_dir()
