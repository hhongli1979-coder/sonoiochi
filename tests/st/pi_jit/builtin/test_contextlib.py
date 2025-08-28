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
"""Test python standard library: contextlib"""

from contextlib import nullcontext

import mindspore
from mindspore import jit, Tensor

from tests.mark_utils import arg_mark
from tests.st.pi_jit.share.utils import assert_equal, assert_executed_by_graph_mode


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_contextlib_nullcontext_v1():
    """
    Feature: contextlib.nullcontext.
    Description: contextlib.nullcontext().
    Expectation: No graph break.
    """

    def fn(x: Tensor, y: Tensor):
        with nullcontext():
            return x + y

    x = mindspore.tensor([1, 2])
    y = mindspore.tensor([3, 4])
    o1 = fn(x, y)

    compiled_fn = jit(fn, capture_mode='bytecode', fullgraph=True)
    o2 = compiled_fn(x, y)

    assert_equal(o1, o2)
    assert_executed_by_graph_mode(compiled_fn)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_contextlib_nullcontext_v2():
    """
    Feature: contextlib.nullcontext.
    Description: contextlib.nullcontext().
    Expectation: No graph break.
    """

    def fn(x: Tensor, y: Tensor):
        with nullcontext() as ctx:
            return x * y

    x = mindspore.tensor([1, 2])
    y = mindspore.tensor([3, 4])
    o1 = fn(x, y)

    compiled_fn = jit(fn, capture_mode='bytecode', fullgraph=True)
    o2 = compiled_fn(x, y)

    assert_equal(o1, o2)
    assert_executed_by_graph_mode(compiled_fn)
