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
"""test the feature of functional"""
import pytest
import numpy as np
import mindspore as ms
from tests.mark_utils import arg_mark
from mindspore._c_expression import ClampFunctional_


clamp = ClampFunctional_()


@arg_mark(plat_marks=['platform_ascend', 'cpu_linux'], level_mark='level0', card_mark='onecard',
          essential_mark='essential')
def test_functional_clamp():
    """
    Feature: Functional.
    Description: Test functional feature with clamp.
    Expectation: Run success
    """
    @ms.jit
    def func(x, min, max):
      return clamp(x, min, max)

    ms.set_context(save_graphs=True, save_graphs_path="ir_functional_clamp")
    x = ms.Tensor([1, 2, 3, 4, 5])
    out_clamp_tensor = func(x, ms.Tensor(2), ms.Tensor(4))
    out_clamp_scalar = func(x, 2, 4)
    expect = ms.Tensor([2, 2, 3, 4, 4])
    assert np.all(out_clamp_tensor.asnumpy() == expect.asnumpy())
    assert np.all(out_clamp_scalar.asnumpy() == expect.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_functional_clamp_default():
    """
    Feature: Functional.
    Description: Test functional feature with clamp.
    Expectation: Run success
    """
    @ms.jit
    def func(x, min):
      return clamp(x, min)

    ms.set_context(save_graphs=True, save_graphs_path="ir_functional_clamp_default")
    out = func(ms.Tensor([1, 2, 3, 4, 5]), ms.Tensor(2))
    expect = ms.Tensor([2, 2, 3, 4, 5])
    assert np.all(out.asnumpy() == expect.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_functional_clamp_any():
    """
    Feature: Functional.
    Description: Test functional feature with clamp.
    Expectation: Run success
    """
    @ms.jit
    def func(x, min, max):
      return clamp(x, min, ms.Tensor(max.asnumpy()))

    ms.set_context(save_graphs=True, save_graphs_path="ir_functional_clamp_any")
    out = func(ms.Tensor([1, 2, 3, 4, 5]), ms.Tensor(2), ms.Tensor(4))
    expect = ms.Tensor([2, 2, 3, 4, 4])
    assert np.all(out.asnumpy() == expect.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_functional_clamp_keyword():
    """
    Feature: Functional.
    Description: Test functional feature with clamp.
    Expectation: Run success
    """
    @ms.jit
    def func(x, min):
      return clamp(x, min, max=ms.Tensor(4)), clamp(x, max=3, min=1)

    ms.set_context(save_graphs=True, save_graphs_path="ir_functional_clamp_keyword")
    out_clamp_tensor, out_clamp_scalar = func(ms.Tensor([1, 2, 3, 4, 5]), ms.Tensor(2))
    assert np.all(out_clamp_tensor.asnumpy() == ms.Tensor([2, 2, 3, 4, 4]).asnumpy())
    assert np.all(out_clamp_scalar.asnumpy() == ms.Tensor([1, 2, 3, 3, 3]).asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_functional_clamp_keyword_any():
    """
    Feature: Functional.
    Description: Test functional feature with clamp.
    Expectation: Run success
    """
    @ms.jit
    def func(x, min, max):
      return clamp(x, min=ms.Tensor(min.asnumpy())), clamp(x, 2, max=int(max.asnumpy()))

    ms.set_context(save_graphs=True, save_graphs_path="ir_functional_clamp_keyword_any")
    out_clamp_tensor, out_clamp_scalar = func(ms.Tensor([1, 2, 3, 4, 5]), ms.Tensor(2), ms.Tensor(4))
    assert np.all(out_clamp_tensor.asnumpy() == ms.Tensor([2, 2, 3, 4, 5]).asnumpy())
    assert np.all(out_clamp_scalar.asnumpy() == ms.Tensor([2, 2, 3, 4, 4]).asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_functional_clamp_exception():
    """
    Feature: Functional.
    Description: Test functional feature with clamp.
    Expectation: Raise expected exception.
    """
    @ms.jit
    def func(x, min, max):
      return clamp(x, min, max)

    with pytest.raises(TypeError) as raise_info:
        func(ms.Tensor([1, 2, 3, 4, 5]), ms.Tensor(2), 4)
    assert "Failed calling clamp with" in str(raise_info.value)
