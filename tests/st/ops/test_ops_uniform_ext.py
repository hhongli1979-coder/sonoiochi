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

import numpy as np
import pytest

import mindspore
from mindspore import JitConfig
from mindspore.nn import Cell
from mindspore.ops.operations.random_ops import UniformExt

from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP

rtol = 1e-3


class UniformExtCell(Cell):
    def __init__(self):
        super().__init__()
        self.uniform = UniformExt()

    def construct(self, x, from_=0., to=1., seed=0, offset=0):
        return self.uniform(x, from_, to, seed, offset)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("context_mode", [
    mindspore.PYNATIVE_MODE,
    mindspore.GRAPH_MODE
])
def test_basic(context_mode):
    """
    Feature: UniformExt
    Description: UniformExt
    Expectation: Success
    """
    os.environ['GRAPH_OP_RUN'] = '1'
    mindspore.set_context(mode=context_mode)

    uniform_cell = UniformExtCell()

    x = random_input([10, 10, 10])
    from_ = 90.0
    to = 100.0

    seed1 = 41
    offset1 = 0

    seed2 = 42
    offset2 = 3

    output1 = uniform_cell(mindspore.tensor(x), from_, to, seed1, offset1).numpy()
    expect1 = uniform_cell(mindspore.tensor(x), from_, to, seed1, offset1).numpy()
    output2 = uniform_cell(mindspore.tensor(x), from_, to, seed2, offset2).numpy()
    expect2 = uniform_cell(mindspore.tensor(x), from_, to, seed2, offset2).numpy()
    np.testing.assert_allclose(output1, expect1, rtol=rtol)

    mean1 = output1.mean()
    std1 = output1.std()

    expect_mean1 = (from_ + to) / 2
    expect_std1 = (to - from_) / np.sqrt(12)

    assert np.isclose(mean1, expect_mean1, rtol=0.01)
    assert np.isclose(std1, expect_std1, rtol=0.1)

    mean2 = output2.mean()
    std2 = output2.std()

    expect_mean2 = (from_ + to) / 2
    expect_std2 = (to - from_) / np.sqrt(12)

    assert np.isclose(mean2, expect_mean2, rtol=0.01)
    assert np.isclose(std2, expect_std2, rtol=0.1)

    assert not np.allclose(output1, output2, rtol=rtol)
    assert not np.allclose(expect1, expect2, rtol=rtol)
    del os.environ['GRAPH_OP_RUN']

@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.parametrize('jit_level', ["O0", "O2"])
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
def test_op(jit_level):
    """
    Feature: TEST_OP
    Description: TEST_OP
    Expectation: Success
    """
    os.environ['GRAPH_OP_RUN'] = '1'
    x1 = random_input((10, 10))
    x2 = random_input((10, 10, 10))

    from_1 = 90.0
    to_1 = 100.0

    from_2 = 190.0
    to_2 = 200.0

    seed1 = 41
    offset1 = 0

    seed2 = 42
    offset2 = 3

    TEST_OP(UniformExtCell(), [
        [mindspore.Tensor(x1), from_1, to_1, seed1, offset1],
        [mindspore.Tensor(x2), from_2, to_2, seed2, offset2],
    ], grad=False, jit_level=jit_level)

    del os.environ['GRAPH_OP_RUN']


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', ['KBK', 'pynative'])
def test_dtypes(mode):
    """
    Feature: supported dtypes
    Description: supported dtypes
    Expectation: Success
    """
    uniform_cell = UniformExtCell()
    if mode == 'KBK':
        mindspore.set_context(mode=mindspore.GRAPH_MODE)
        uniform_cell.set_jit_config(JitConfig(jit_level="O0"))
    elif mode == 'pynative':
        mindspore.set_context(mode=mindspore.PYNATIVE_MODE)

    dtypes = [
        mindspore.bool_,
        mindspore.int8,
        mindspore.int16,
        mindspore.int32,
        mindspore.int64,
        mindspore.uint8,
        mindspore.float16,
        mindspore.float32,
        mindspore.float64,
    ]
    for dtype in dtypes:
        x = mindspore.ops.ones((2, 2), dtype=dtype)
        x = uniform_cell(x)
        assert dtype == x.dtype


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.parametrize('mode', ['KBK', 'pynative'])
def test_bf16(mode):
    """
    Feature: support bf16
    Description: support bf16
    Expectation: Success
    """
    uniform_cell = UniformExtCell()
    if mode == 'KBK':
        mindspore.set_context(mode=mindspore.GRAPH_MODE)
        uniform_cell.set_jit_config(JitConfig(jit_level="O0"))
    elif mode == 'pynative':
        mindspore.set_context(mode=mindspore.PYNATIVE_MODE)

    dtype = mindspore.bfloat16
    x = mindspore.ops.ones((2, 2), dtype=dtype)
    x = uniform_cell(x)
    assert dtype == x.dtype


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', ['KBK', 'pynative'])
def test_cast(mode):
    """
    Feature: support tensor(scalar)/number cast to double
    Description: support tensor(scalar)/number cast to double
    Expectation: Success
    """
    uniform_cell = UniformExtCell()
    if mode == 'KBK':
        mindspore.set_context(mode=mindspore.GRAPH_MODE)
        uniform_cell.set_jit_config(JitConfig(jit_level="O0"))
    elif mode == 'pynative':
        mindspore.set_context(mode=mindspore.PYNATIVE_MODE)

    x = mindspore.ops.ones((2, 2))
    uniform_cell(x, True)
    uniform_cell(x, 1)
    uniform_cell(x, mindspore.tensor(True))
    uniform_cell(x, 1.)
    uniform_cell(x, mindspore.tensor(1))
    uniform_cell(x, mindspore.tensor(1.))


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', ['KBK', 'pynative'])
def test_exception(mode):
    """
    Feature: UniformExt exception
    Description: 'from_' should be less than 'to'
    Expectation: raise RuntimeError
    """
    uniform_cell = UniformExtCell()
    if mode == 'KBK':
        mindspore.set_context(mode=mindspore.GRAPH_MODE)
        uniform_cell.set_jit_config(JitConfig(jit_level="O0"))
    elif mode == 'pynative':
        mindspore.set_context(mode=mindspore.PYNATIVE_MODE)

    x = mindspore.ops.ones((2, 2))

    with pytest.raises(RuntimeError):
        uniform_cell(x, 1, 0)


def random_input(shape):
    return np.random.rand(*shape).astype(np.float32)
