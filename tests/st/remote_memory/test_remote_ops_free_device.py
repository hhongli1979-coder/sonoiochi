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
import pytest
import numpy as np
import mindspore as ms
from mindspore import mutable
from mindspore import jit, ops
from mindspore import Tensor, Parameter
from mindspore.nn import Cell
from tests.mark_utils import arg_mark

@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
    def test_remote_ops_free_device():
    """
    Feature: Remote memory base operator
    Description: Base scene.
    Expectation: No Exception.
    """
    ms.set_context(device_id=0)

    @jit
    def foo(x):
        y = ops.auto_generate.CopyToRemote()(x)
        a = ops.auto_generate.FreeDevice()(x)
        return a

    x = Tensor([1, 2, 3, 4])
    y = foo(x)
    assert y.dtype == ms.bool_
@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_remote_ops_copy_to_and_free_device():
    """
    Feature: Remote memory base operator
    Description: Base scene.
    Expectation: Throw RuntimeError.
    """
    ms.set_context(device_id=0)

    @jit
    def foo(x):
        y = ops.auto_generate.CopyToRemote()(x)
        a = ops.auto_generate.FreeDevice()(x)
        b = ops.depend(y, a)
        z = ops.auto_generate.CopyToRemote()(x, b)
        return b, z

    with pytest.raises(RuntimeError) as err:
        x = Tensor([1, 2, 3, 4])
        y, z = foo(x)
        print(f'y: {y}, device of z: {z.device}')
    assert "The first input of Primitive 'CopyToRemote' has been released before." in str(err.value)
@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_remote_ops_free_device_copy():
    """
    Feature: Remote memory base operator
    Description: Base scene.
    Expectation: No Exception.
    """
    ms.set_context(device_id=0)

    @jit
    def foo(x):
        y = ops.auto_generate.CopyToRemote()(x)
        a = ops.auto_generate.FreeDevice()(x)
        b = ops.depend(y, a)
        z = ops.auto_generate.CopyToDevice()(y,b)
        c = ops.auto_generate.FreeDevice()(z)
        return c
    x = Tensor([1, 2, 3, 4])
    ret = foo(x)
    assert ret.dtype == ms.bool_