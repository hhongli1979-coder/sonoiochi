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
# ============================================================================
""" test_list_extend """
import pytest
import numpy as np
import mindspore as ms


@pytest.mark.skip(reason="empty list used as PyExecute input is not supported yet")
@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_list_append_tensor():
    """
    Feature: list extend.
    Description: support list extend.
    Expectation: No exception.
    """

    ms.set_context(jit_syntax_level=ms.STRICT)

    @ms.jit
    def append_func():
        x = ms.mutable([ms.Tensor(1), ms.Tensor(2)], dynamic_len=True)
        y = ms.Tensor(3)
        return x.append(y)

    out = append_func()

    assert np.all(out[0].asnumpy() == ms.Tensor(1).asnumpy())
    assert np.all(out[1].asnumpy() == ms.Tensor(2).asnumpy())
    assert np.all(out[2].asnumpy() == ms.Tensor(3).asnumpy())
