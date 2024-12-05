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


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='allcards', essential_mark='essential')
def test_dvm_allreduce():
    """
    Feature: DVM operator test.
    Description: msrun dvm allreduce 8P case.
    Expectation: success
    """
    os.environ["MS_ENABLE_DVM_COMM"] = "on"
    return_code = os.system(
        "msrun --worker_num=4 --local_worker_num=4 --join=True --log_dir=./output_allreduce "\
        "pytest -s test_dvm_allreduce.py"
    )
    del os.environ["MS_ENABLE_DVM_COMM"]
    assert return_code == 0


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='allcards', essential_mark='essential')
def test_dvm_matmul_allreduce():
    """
    Feature: DVM operator test.
    Description: msrun dvm matmul + allreduce 8P case.
    Expectation: success
    """
    os.environ["MS_ENABLE_DVM_COMM"] = "on"
    return_code = os.system(
        "msrun --worker_num=4 --local_worker_num=4 --join=True --log_dir=./output_matmul_allreduce "\
        "pytest -s test_dvm_matmul_allreduce.py"
    )
    del os.environ["MS_ENABLE_DVM_COMM"]
    assert return_code == 0
