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
from tests.mark_utils import arg_mark

@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_matmul_allreduce_addrmsnorm_forward():
    """
    Feature: Test MatmulAllReduceAddRmsNorm forward.
    Description: Test in kbk and pynative mode with dtype float16 and bfloat16
    Expectation: the result is the same with the expect output
    """
    ret = os.system("msrun --worker_num=1 --local_worker_num=1 --join=True --log_dir=msrun_log pytest -s --disable-warnings "
                    "matmul_allreduce_add_rmsnrom.py::test_matmul_allreduce_addrmsnorm_forward > log_msrun 2>&1 &")
    assert ret == 0


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_matmul_allreduce_addrmsnorm_forward_dynamic_shape():
    """
    Feature: test MatmulAllReduceAddRmsNorm forward with dynamic shape input
    Description: test in kbk and pynative mode with dtype float16 and bfloat16
    Expectation: the result is the same with the expect output
    """
    ret = os.system("msrun --worker_num=1 --local_worker_num=1 --join=True pytest -s --disable-warnings "
                    "matmul_allreduce_add_rmsnrom.py::test_matmul_allreduce_addrmsnorm_forward_dynamic_shape")
    assert ret == 0


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_matmul_allreduce_addrmsnorm_forward_fusion():
    """
    Feature: test MatmulAllReduceAddRmsNorm forward ir fusion pass
    Description: test in kbk mode with dtype float16 and bfloat16
    Expectation: the result is the same with the expect output
    """
    ret = os.system("msrun --worker_num=1 --local_worker_num=1 --join=True pytest -s --disable-warnings "
                    "matmul_allreduce_add_rmsnrom.py::test_matmul_allreduce_addrmsnorm_forward_fusion")
    assert ret == 0


if __name__ == "__main__":
    test_matmul_allreduce_addrmsnorm_forward()
    # test_matmul_allreduce_addrmsnorm_forward_dynamic_shape()
    # test_matmul_allreduce_addrmsnorm_forward_fusion()
