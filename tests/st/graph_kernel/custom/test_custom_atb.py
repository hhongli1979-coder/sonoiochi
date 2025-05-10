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
""" tests_custom_pyboost """

import numpy as np
import mindspore as ms
from mindspore.ops import CustomOpBuilder
from tests.mark_utils import arg_mark
import os


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_pyboost_atb():
    """
    Feature: CustomOpBuilder.
    Description: Custom atb op.
    Expectation: success.
    """

    ms.set_device("Ascend")
    # src_list = ['atb_case/atb_common.cpp',
    #             'atb_case/operation_cache_compute.cpp',
    #             'atb_case/swiglu.cpp']
    # atb_home = os.getenv("ATB_HOME_PATH")
    # include_paths = [
    #     atb_home + "/include",
    # ]
    # ldflags = f'-L{atb_home}/lib -l atb'
    my_ops = CustomOpBuilder("atb_ops", "atb_case/swiglu.cpp", enable_atb=True).load()
    x = np.random.rand(8, 32).astype(np.float16)
    output = my_ops.npu_swiglu(ms.Tensor(x), -1)
    print(output)
