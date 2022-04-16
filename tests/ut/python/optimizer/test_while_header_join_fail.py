# Copyright 2022 Huawei Technologies Co., Ltd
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
from mindspore.nn import Cell
from mindspore import Tensor, dtype, context


def test_shape_join_fail():
    """
    Feature: Static analysis of while.
    Description: Test shape join exception of while header when header args format are not same.
    Expectation: Raising a ValueError exception.
    """

    class Net(Cell):
        def __init__(self):
            super().__init__()
            self.ini_flg = Tensor(True, dtype.bool_)
            self.false_flg = Tensor([False], dtype.bool_)

        def construct(self, x, y):
            finish_flg = self.ini_flg
            while finish_flg:
                x = x + 1
                finish_flg = self.false_flg
            return x, y

    with pytest.raises(ValueError) as info:
        x = Tensor([0], dtype.int32)
        y = Tensor([10], dtype.int32)
        net = Net()
        net(x, y)
    assert "Shape Join Failed" in str(info.value)


def test_shape_join_success():
    """
    Feature: Static analysis of while.
    Description: Test shape join exception of while header when header args format are not same.
    Expectation: Raising a ValueError exception.
    """

    class Net(Cell):
        def __init__(self):
            super().__init__()
            self.ini_flg = Tensor([True], dtype.bool_)
            self.false_flg = Tensor([False], dtype.bool_)

        def construct(self, x, y):
            finish_flg = self.ini_flg
            while finish_flg:
                x = x + 1
                finish_flg = self.false_flg
            return x, y

    context.set_context(save_graphs=True, save_graphs_path="./graph_ir")
    x = Tensor([0], dtype.int32)
    y = Tensor([10], dtype.int32)
    net = Net()
    net(x, y)


def test_shape_join_fail_cond_not():
    """
    Feature: Static analysis of while.
    Description: Test shape join exception of while header with `not` operation when header args format are not same.
    Expectation: Raising a ValueError exception.
    """

    class Net(Cell):
        def __init__(self):
            super().__init__()
            self.ini_flg = Tensor(False, dtype.bool_)
            self.true_flg = Tensor([True], dtype.bool_)

        def construct(self, x, y):
            finish_flg = self.ini_flg
            while not finish_flg:
                x = x + 1
                finish_flg = self.true_flg
            return x, y

    x = Tensor([0], dtype.int32)
    y = Tensor([10], dtype.int32)
    net = Net()
    net(x, y)


def test_type_join_fail():
    """
    Feature: Static analysis of while.
    Description: Test shape join exception of while header when header args format are not same.
    Expectation: Raising a ValueError exception.
    """

    class Net(Cell):
        def __init__(self):
            super().__init__()
            self.int_one = Tensor(1, dtype.int32)
            self.float_ten = Tensor(10, dtype.float32)

        def construct(self, x, y):
            num = self.int_one
            while num < 10:
                x = x + 1
                num = self.float_ten
            return x, y

    with pytest.raises(TypeError) as info:
        x = Tensor([0], dtype.int32)
        y = Tensor([10], dtype.int32)
        net = Net()
        net(x, y)
    assert "Type Join Failed" in str(info.value)
