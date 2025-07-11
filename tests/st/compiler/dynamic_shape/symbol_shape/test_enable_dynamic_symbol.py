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
import shutil
import numpy as np
import mindspore as ms
from mindspore import ops, Tensor, Symbol, enable_dynamic
from mindspore.ops import functional as F
from mindspore.common.api import jit
from tests.mark_utils import arg_mark
import pytest


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_enable_dynamic_symbol_shape_inputs():
    """
    Feature: Dynamic shape with symbolic info
    Description: Test symbolic_shape by set enable_dynamic
    Expectation: success
    """
    s1 = Symbol(max=6, divisor=3) # the value can be 3, 6
    s2 = Symbol(unique=True)
    x_dyn = Tensor(shape=[1, s1, s2], dtype=ms.float32)
    y_dyn = Tensor(shape=[1, s2, s1], dtype=ms.float32)

    @enable_dynamic(x=x_dyn, y=y_dyn)
    @jit
    def add_func(x, y):
        return F.tensor_add(x, y)

    with pytest.raises(ValueError):
        x = Tensor(np.ones((1, 12, 12), np.float32))
        add_func(x, x)  # s1 > max

    with pytest.raises(ValueError):
        x = Tensor(np.ones((1, 3, 6), np.float32))
        y = Tensor(np.ones((1, 1, 6), np.float32))
        add_func(x, y)  # s2 is unique, but y.shape[1] != x.shape[2]

    with pytest.raises(ValueError):
        x = Tensor(np.ones((1, 5, 5), np.float32))
        add_func(x, x)  # s1.divisor = 3, but x.shape[1] == 5

    x = Tensor(np.ones((1, 3, 3), np.float32))
    assert add_func(x, x).shape == (1, 3, 3)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_enable_dynamic_symbol_shape_grad():
    """
    Feature: Dynamic shape with symbolic info
    Description: Test symbolic_shape by set enable_dynamic
    Expectation: success
    """
    os.environ['MS_DEV_DUMP_IR_PASSES'] = "validate"
    s1 = Symbol(max=10, unique=True)
    s2 = Symbol(min=2, unique=True)
    x_dyn = Tensor(shape=[1, s1, s1], dtype=ms.float32)
    y_dyn = Tensor(shape=[2, s2, s2], dtype=ms.float32)

    @enable_dynamic(x=x_dyn, y=y_dyn)
    @jit
    def add_func(x, y):
        return F.tensor_add(x, y)

    def grad_add_func(foo, x, y):
        return ops.grad(foo)(x, y)

    dir_path = 'ir'
    target_str = "-> (S"
    found_file = False
    if os.path.isdir(dir_path):
        shutil.rmtree(dir_path)
        print(f"Directory '{dir_path}' has been deleted.")

    ms.set_context(save_graphs=True, save_graphs_path="./ir")

    x = Tensor(np.ones((1, 8, 8), np.float32))
    y = Tensor(np.ones((2, 8, 8), np.float32))
    assert grad_add_func(add_func, x, y).shape == (1, 8, 8)
    if not os.path.isdir(dir_path):
        raise NotADirectoryError(f"'{dir_path}' is not a valid directory.")

    for filename in os.listdir(dir_path):
        if 'validate' in filename:
            file_path = os.path.join(dir_path, filename)
            found_file = True
            with open(file_path, 'r') as f:
                content = f.read()
                assert target_str in content

    assert found_file, f"No ir file containing '27_validate' found in '{dir_path}'"
    shutil.rmtree(dir_path)
    os.unsetenv('MS_DEV_DUMP_IR_PASSES')
