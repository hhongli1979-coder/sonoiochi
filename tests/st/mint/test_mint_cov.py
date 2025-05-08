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
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint
from tests.st.utils import test_utils
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from tests.mark_utils import arg_mark


def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)

@test_utils.run_with_cell
def cov_forward_func(input_x, correction=1, fweights=None, aweights=None):
    return mint.cov(input_x, correction=correction, fweights=fweights, aweights=aweights)


@arg_mark(plat_marks=['platform_ascend910b'],
          level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_mint_cov_normal0(mode):
    """
    Feature: mint.cov
    Description: Verify the result of mint.cov
    Expectation: success
    """
    ms.context.set_context(mode=mode)
    x = [[0., 5., 7.], [3., 5., 0.]]
    correction = 1
    fweights = [5, 2, 4]
    aweights = [0.4588, 0.9083, 0.7616]

    expect = [[10.146146, -3.47241], [-3.47241, 4.716825]]
    output = cov_forward_func(ms.Tensor(x), correction, ms.Tensor(fweights), ms.Tensor(aweights))

    assert np.allclose(output.asnumpy(), expect)


@arg_mark(plat_marks=['platform_ascend910b'],
          level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_mint_cov_normal1(mode):
    """
    Feature: mint.cov
    Description: Verify the result of mint.cov
    Expectation: success
    """
    ms.context.set_context(mode=mode)
    x = [[0., 5., 7.], [3., 5., 0.]]
    correction = 1
    aweights = [0.4588, 0.9083, 0.7616]

    expect = [[10.393954, -3.459811], [-3.459811, 7.581305]]
    output = cov_forward_func(ms.Tensor(x), correction, aweights=ms.Tensor(aweights))

    assert np.allclose(output.asnumpy(), expect)


@arg_mark(plat_marks=['platform_ascend910b'],
          level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_mint_cov_normal2(mode):
    """
    Feature: mint.cov
    Description: Verify the result of mint.cov
    Expectation: success
    """
    ms.context.set_context(mode=mode)
    x = [[0., 5., 7.], [3., 5., 0.]]
    correction = 1
    fweights = [5, 2, 4]

    expect = [[11.472727, -3.636364], [-3.636364, 3.818182]]
    output = cov_forward_func(ms.Tensor(x), correction, fweights=ms.Tensor(fweights))

    assert np.allclose(output.asnumpy(), expect)


@arg_mark(plat_marks=['platform_ascend910b'],
          level_mark='level2', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_mint_cov_normal3(mode):
    """
    Feature: mint.cov
    Description: Verify the result of mint.cov
    Expectation: success
    """
    ms.context.set_context(mode=mode)
    x = [[0., 5., 7.], [3., 5., 0.]]
    correction = 1

    expect = [[13.000000, -3.500000], [-3.500000, 6.333333]]
    output = cov_forward_func(ms.Tensor(x), correction)

    assert np.allclose(output.asnumpy(), expect)


@arg_mark(plat_marks=['platform_ascend910b'],
          level_mark='level2', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_mint_cov_normal4(mode):
    """
    Feature: mint.cov
    Description: Verify the result of mint.cov with 1d input
    Expectation: success
    """
    ms.context.set_context(mode=mode)
    x = [0., 5., 7.]
    correction = 1
    fweights = [5, 2, 4]
    aweights = [0.4588, 0.9083, 0.7616]

    expect = [10.146145]
    output = cov_forward_func(ms.Tensor(x), correction, ms.Tensor(fweights), ms.Tensor(aweights))

    assert np.allclose(output.asnumpy(), expect)


@arg_mark(plat_marks=['platform_ascend910b'],
          level_mark='level2', card_mark='onecard', essential_mark='unessential')
def test_mint_cov_dynamic():
    """
    Feature: Test cov with dynamic shape in graph mode using TEST_OP.
    Description: call mint.cov with valid input and index.
    Expectation: return the correct value.
    """
    x1 = generate_random_input((2, 3), np.float32)
    correction1 = 1
    fweights1 = [5, 2, 4]
    aweights1 = [0.4588, 0.9083, 0.7616]

    x2 = generate_random_input((4,), np.float32)
    correction2 = 0
    fweights2 = [5, 2, 4, 3]
    aweights2 = [0.4588, 0.9083, 0.7616, 0.5]

    TEST_OP(cov_forward_func,
            [[ms.Tensor(x1), correction1, ms.Tensor(fweights1), ms.Tensor(aweights1)],
             [ms.Tensor(x2), correction2, ms.Tensor(fweights2), ms.Tensor(aweights2)]],
            'cov', disable_mode=['GRAPH_MODE'], disable_input_check=True)
