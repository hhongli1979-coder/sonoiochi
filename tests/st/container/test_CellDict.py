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
import mindspore as ms
import mindspore.nn as nn
from mindspore import context, Tensor
import numpy as np


class TestAccessMethodNet(nn.Cell):
    def __init__(self):
        super.__init__()
        self.cell_dict = nn.CellDict({'pool2d': nn.MaxPool2d(7),
                                      'dense': nn.Dense(2, 2)})

    def set_celldict_item(self, key, value):
        self.cell_dict[key] = value

    def get_celldict_item(self, key):
        return self.cell_dict[key]

    def del_celldict_item(self, key):
        del self.cell_dict[key]

    def is_key_exist_in_cell_dict(self, key):
        return key in self.cell_dict

    def construct(self, x, key):
        return self.cell_dict[key](x)

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_celldict_access_method(mode):
    """
    Feature: CellDict.__setitem__(), CellDict.__getitem__(), CellDict.__delitem__()
    Description: Verify the result of CellDict.__setitem__(), CellDict.__getitem__(), CellDict.__delitem__().
    Expectation: success
    """
    net = TestAccessMethodNet()
    is_key_exist = net.is_key_exist_in_cell_dict('conv2d')
    assert is_key_exist is False

    x = Tensor(np.ones([1, 2, 2, 3]), ms.float32)
    conv2d_op = nn.Conv2d(2, 4, 4)
    expect_output = conv2d_op(x)
    net.set_celldict_item('conv2d', nn.Conv2d(2, 4, 4))
    output1 = net(x, 'conv2d')
    output2 = net.get_celldict_item('conv2d')
    assert np.allclose(output1.asnumpy(), expect_output.asnumpy())
    assert np.allclose(output2.asnumpy(), expect_output.asnumpy())
    is_key_exist = net.is_key_exist_in_cell_dict('conv2d')
    assert is_key_exist is True

    net.del_celldict_item('conv2d')
    is_key_exist = net.is_key_exist_in_cell_dict('conv2d')
    assert is_key_exist is False


class TestContainsMethodNet(nn.Cell):
    def __init__(self):
        super.__init__()
        self.cell_dict = nn.CellDict({'conv2d': nn.Conv2d(2, 4, 4),
                                      'pool2d': nn.MaxPool2d(7),
                                      'dense': nn.Dense(2, 2)})

    def is_key_exist_in_cell_dict(self, key):
        return key in self.cell_dict

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_celldict_contains_method(mode):
    """
    Feature: CellDict.__contains__()
    Description: Verify the result of CellDict.__contains__().
    Expectation: success
    """
    net = TestContainsMethodNet()
    key1 = 'conv2d'
    key2 = 'dense'
    key3 = 'conv'

    output = net.is_key_exist_in_cell_dict(key1)
    assert output is True

    output = net.is_key_exist_in_cell_dict(key2)
    assert output is True

    output = net.is_key_exist_in_cell_dict(key3)
    assert output is False


class TestClearMethodNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.cell_dict = nn.CellDict({'conv2d': nn.Conv2d(20, 20, 5),
                                      'pool2d': nn.MaxPool2d(7)})
        self.clear()


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_celldict_clear_method(mode):
    """
    Feature: CellDict.clear()
    Description: Verify the result of CellDict.clear().
    Expectation: success
    """
    net = TestClearMethodNet()
    output = list(net.parameters_and_names())
    assert len(output) == 0


class TestPopMethodNet():
    def __init__(self):
        super.__init__()
        self.cell_dict = nn.CellDict({'conv2d': nn.Conv2d(2, 4, 4)})

    def pop(self, key):
        pop_value = self.cell_dict.pop(key)
        return pop_value

    def construct(self, x, key):
        if self.cell_dict is None:
            return None
        output = self.cell_dict[key](x)
        return output


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_celldict_pop_method(mode):
    """
    Feature: CellDict.pop()
    Description: Verify the result of CellDict.pop().
    Expectation: success
    """
    net = TestPopMethodNet()
    x = Tensor(np.ones([1, 2, 2, 3]), ms.float32)
    before_pop_list = list(net.parameters_and_names())
    assert len(before_pop_list) == 2
    expect_output = net('conv2d', x)
    pop_cell = net.pop('conv2d')
    assert len(before_pop_list) == 1
    output = pop_cell(x)
    assert np.allclose(output.asnumpy(), expect_output.asnumpy())


class TestKeysMethodNet(nn.Cell):
    def __init__(self):
        super.__init__()
        self.cell_dict = nn.CellDict({'conv2d': nn.Conv2d(2, 4, 4),
                                      'pool2d': nn.MaxPool2d(7),
                                      'dense': nn.Dense(2, 2)})

    def get_cell_dict_keys(self):
        return list(self.cell_dict.keys())


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_celldict_keys_method(mode):
    """
    Feature: CellDict.keys()
    Description: Verify the result of CellDict.keys().
    Expectation: success
    """
    expect_keys = ['conv2d', 'pool2d', 'dense']
    net = TestKeysMethodNet()
    cell_dict_keys = net.get_cell_dict_keys()
    for i in range(3):
        assert cell_dict_keys[i] == expect_keys[i]


class TestValuesMethodNet(nn.Cell):
    def __init__(self):
        super.__init__()
        self.cell_dict = nn.CellDict({'conv2d': nn.Conv2d(2, 4, 4),
                                      'pool2d': nn.MaxPool2d(7),
                                      'dense': nn.Dense(2, 2)})

    def get_cell_dict_values(self):
        return self.cell_dict.values()

    def construct(self, x):
        x = self.cell_dict['conv2d'](x)
        x = self.cell_dict['pool2d'](x)
        x = self.cell_dict['dense'](x)
        return x


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_celldict_values_method(mode):
    """
    Feature: CellDict.values()
    Description: Verify the result of CellDict.values().
    Expectation: success
    """
    net = TestValuesMethodNet()
    x = Tensor(np.ones([1, 2, 2, 3]), ms.float32)
    expect_output = net(x)
    cell_dict_values = net.get_cell_dict_values()
    for cell in cell_dict_values:
        x = cell(x)
    output = x
    assert np.allclose(output.asnumpy(), expect_output.asnumpy())


class TestItemsMethodNet(nn.Cell):
    def __init__(self):
        super.__init__()
        self.cell_dict = nn.CellDict({'conv2d': nn.Conv2d(2, 4, 4),
                                      'pool2d': nn.MaxPool2d(7),
                                      'dense': nn.Dense(2, 2)})

    def celldict_items(self):
        return self.cell_dict.items()

    def construct(self, x):
        for key, cell in iter(self.cell_dict):
            x = cell(x)
        return x


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_celldict_items_method(mode):
    """
    Feature: CellDict.items()
    Description: Verify the result of CellDict.items().
    Expectation: success
    """
    x = Tensor(np.ones([1, 2, 2, 3]), ms.float32)
    net = TestItemsMethodNet()
    for key, cell in net.celldict_items():
        x = cell(x)
    expect_output = x
    output = net(x)
    assert np.allclose(output.asnumpy(), expect_output.asnumpy())


class TestUpdateMethodNet(nn.Cell):
    def __init__(self):
        super.__init__()
        self.cell_dict = nn.CellDict({'conv2d': nn.Conv2d(2, 4, 4),
                                      'pool2d': nn.MaxPool2d(7),
                                      'dense': nn.Dense(2, 2)})

    def update_celldict(self, cell_list):
        self.cell_dict.update(cell_list)

    def construct(self, x):
        for key, cell in iter(self.cell_dict):
            x = cell(x)
        return x


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_celldict_update_method(mode):
    """
    Feature: CellDict.update()
    Description: Verify the result of CellDict.update().
    Expectation: success
    """
    x = Tensor(np.ones([1, 2, 2, 3]), ms.float32)
    cell_dict = {'conv2d': nn.Conv2d(2, 4, 4), 'pool2d': nn.MaxPool2d(7), 'dense': nn.Dense(2, 2)}
    net = TestUpdateMethodNet()
    for key, cell in iter(cell_dict):
        x = cell(x)
    expect_output = x
    output = net(x)
    assert np.allclose(output.asnumpy(), expect_output.asnumpy())

    cell_iterable = [['prelu', nn.PReLU()], ['lrelu', nn.LeakyReLU()]]
    net.updates(cell_iterable)
    for key, cell in iter(cell_iterable):
        expect_output = cell(expect_output)
    output = net(x)
    assert np.allclose(output.asnumpy(), expect_output.asnumpy())


class TestParaNameNet(nn.Cell):
    def __init__(self):
        super.__init__()
        self.cell_dict1 = nn.CellDict({'conv2d': nn.Conv2d(2, 4, 4),
                                      'bn': nn.BatchNorm2d(20)})

    def cell_dict_para_and_names(self):
        return self.cell_dict1.parameters_and_names()

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_para_names(mode):
    """
    Feature: Verify if the parameter names in CellDict are correct.
    Description: Verify if the parameter names in CellDict are correct.
    Expectation: success
    """
    expect_para_names = ['cell_dict1.conv.weight', 'cell_dict1.bn.moving_mean',
                         'cell_dict1.bn.moving_variance', 'cell_dict1.bn.gamma',
                         'cell_dict1.bn.beta']
    net = TestParaNameNet()
    for para_name in net.cell_dict_para_and_names():
        assert para_name in expect_para_names


class TestDuplicateParaNameNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.cell_dict1 = nn.CellDict({'conv2d': nn.Conv2d(20, 20, 5),
                                       'pool2d': nn.MaxPool2d(7)})
        self.cell_dict2 = nn.CellDict({'conv2d': nn.Conv2d(20, 20, 5),
                                       'pool2d': nn.MaxPool2d(7)})

    def construct(self, x1, x2):
        a = self.cell_dict1['conv2d'](x1)
        b = self.cell_dict1['conv2d'](x2)
        return a + b


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_duplicate_para_name_case(mode):
    """
    Feature: Verify the same parameter names of two cells in two CellDicts within the same net
             can be distinguished.
    Description: Verify the same parameter names of two cells in two CellDicts within the same net
                 can be distinguished.
    Expectation: success
    """
    x1 = Tensor(np.ones([1, 2, 2, 3]), ms.float32)
    x2 = Tensor(np.ones([2, 4, 4, 6]), ms.float32)
    net = TestParaNameNet()
    conv2d = nn.Conv2d(20, 20, 5)
    a = conv2d(x1)
    b = conv2d(x2)
    expect_output = a + b
    output = net(x1, x2)
    assert np.allclose(output.asnumpy(), expect_output.asnumpy())
