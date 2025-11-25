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
# ==============================================================================
import pytest
import numpy as np
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor, context
from tests.mark_utils import arg_mark


class ParamListNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.param = ms.Parameter(ms.tensor([1, 2, 3]))
        self.param_list = nn.ParameterList([ms.Parameter(ms.tensor([1, 1, 1])), ms.Parameter(ms.tensor([2, 2, 2])),
                                            ms.Parameter(ms.tensor([3, 3, 3]))])

        self.param_list.append(ms.Parameter(ms.tensor([4, 4, 4])))

    def construct(self, x):
        for parameter in self.param_list:
            x += parameter
        return x


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_parameter_list(mode):
    """
    Feature: Check the name of parameters in ParameterList and calculation result.
    Description: Check the name of parameters in ParameterList and calculation result.
    Expectation: No exception.
    """
    context.set_context(mode=mode)
    x = Tensor([1, 1, 1], dtype=ms.float32)
    net = ParamListNet()
    res = net(x)
    assert np.allclose(res.asnumpy(), np.array([11, 11, 11]))
    net.param_list.append(ms.Parameter(ms.tensor([5, 5, 5])))
    param_names = ["param", "param_list.0", "param_list.1", "param_list.2", "param_list.3", "param_list.4"]
    for i, (name, param) in enumerate(net.parameters_and_names()):
        assert name == param.name
        assert name == param_names[i]


class ParamDictNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.param = ms.Parameter(ms.tensor([1, 2, 3]))
        self.param_dict = nn.ParameterDict({"param_1": ms.Parameter(ms.tensor([1, 1, 1])),
                                            "param_2": ms.Parameter(ms.tensor([2, 2, 2])),
                                            "param_3": ms.Parameter(ms.tensor([3, 3, 3]))})

        self.param_dict.update({"param_4": ms.Parameter(ms.tensor([4, 4, 4]))})

    def construct(self, x):
        for _, parameter in self.param_dict.items():
            x += parameter
        return x


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_parameter_dict(mode):
    """
    Feature: Check the name of parameters in ParameterList and calculation result.
    Description: Check the name of parameters in ParameterList and calculation result.
    Expectation: No exception.
    """
    context.set_context(mode=mode)
    x = Tensor([1, 1, 1], dtype=ms.float32)
    net = ParamDictNet()
    res = net(x)
    assert np.allclose(res.asnumpy(), np.array([11, 11, 11]))
    param_names = ["param", "param_dict.param_1", "param_dict.param_2", "param_dict.param_3", "param_dict.param_4",
                   "param_dict.param_5"]
    net.param_dict.update((("param_5", ms.Parameter(ms.tensor([5, 5, 5]))),))

    for i, (name, param) in enumerate(net.parameters_and_names()):
        assert name == param.name
        assert name == param_names[i]


class NetB(nn.Cell):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.param_b = ms.Parameter(ms.tensor([2]))

    def construct(self, x):
        x = self.net(x)
        return x * self.param_b


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_nested_parameter_list(mode):
    """
    Feature: Check the name of parameters in ParameterList and calculation result.
    Description: Check the name of parameters in ParameterList and calculation result.
    Expectation: No exception.
    """
    context.set_context(mode=mode)
    x = Tensor([1, 1, 1], dtype=ms.float32)
    net = ParamListNet()
    net_b = NetB(net)
    res = net_b(x)
    assert np.allclose(res.asnumpy(), np.array([22, 22, 22]))
    param_names = ["param_b", "net.param", "net.param_list.0", "net.param_list.1", "net.param_list.2",
                   "net.param_list.3",
                   "net.param_list.4"]
    for i, (name, param) in enumerate(net_b.parameters_and_names()):
        assert name == param.name
        assert name == param_names[i]


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_nested_parameter_dict(mode):
    """
    Feature: Check the name of parameters in ParameterList and calculation result.
    Description: Check the name of parameters in ParameterList and calculation result.
    Expectation: No exception.
    """
    # context.set_context(mode=mode)
    x = Tensor([1, 1, 1], dtype=ms.float32)
    net = ParamDictNet()
    net_b = NetB(net)
    res = net_b(x)
    assert np.allclose(res.asnumpy(), np.array([22, 22, 22]))
    net.param_dict.update((("param_5", ms.Parameter(ms.tensor([5, 5, 5]))),))
    param_names = ["param_b", "net.param", "net.param_dict.param_1", "net.param_dict.param_2", "net.param_dict.param_3",
                   "net.param_dict.param_4", "net.param_dict.param_5"]
    for i, (name, param) in enumerate(net_b.parameters_and_names()):
        assert name == param.name
        assert name == param_names[i]
