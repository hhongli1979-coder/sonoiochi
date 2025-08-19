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
"""Test python import statements"""

import mindspore
from mindspore import jit, Tensor

from tests.mark_utils import arg_mark
from tests.st.pi_jit.share.utils import assert_equal, assert_executed_by_graph_mode


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_from_a_import_b_v1():
    """
    Feature: import statements.
    Description: from a import b.
    Expectation: No graph break.
    """

    def fn(x: Tensor, values: list):
        # IMPORT_NAME + IMPORT_FROM
        from itertools import chain

        for i in chain.from_iterable(values):
            x = x + i
        return x

    x = mindspore.tensor([1, 2])
    values = [(1, 2), (mindspore.tensor([1, 1]), mindspore.tensor([1, 2]))]

    o1 = fn(x, values)

    compiled_fn = jit(fn, capture_mode='bytecode', fullgraph=True)
    o2 = compiled_fn(x, values)

    assert_equal(o1, o2)
    assert_executed_by_graph_mode(compiled_fn)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_from_a_import_b_v2():
    """
    Feature: import statements.
    Description: from a import b.
    Expectation: No graph break.
    """

    def fn(x: Tensor, y: Tensor):
        # IMPORT_NAME + IMPORT_FROM
        from tests.st.pi_jit.builtin.import_utils import add

        z = add(x, y)
        return z * 2

    x = mindspore.tensor([1, 2])
    y = mindspore.tensor([3, 4])

    o1 = fn(x, y)

    compiled_fn = jit(fn, capture_mode='bytecode', fullgraph=True)
    o2 = compiled_fn(x, y)

    assert_equal(o1, o2)
    assert_executed_by_graph_mode(compiled_fn)
