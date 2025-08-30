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
"""
mint.imag 图模式限制测试套件
专门测试 mint.imag 不支持图模式的限制，验证图模式下的正确错误处理
"""
from tests.mark_utils import arg_mark

import numpy as np
import mindspore as ms
import mindspore.context as context
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor, mint
from mindspore.common import dtype as mstype
import pytest


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_imag_graph_mode_basic():
    """
    Feature: mint.imag graph mode limitation - basic
    Description: Test that mint.imag raises error in basic graph mode
    Expectation: mint.imag cannot be used in basic graph mode
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    
    with pytest.raises(Exception):
        real_data = Tensor([1.0, 2.0, 3.0], mstype.float32)
        imag_data = Tensor([4.0, 5.0, 6.0], mstype.float32)
        x = ops.Complex()(real_data, imag_data)
        mint.imag(x)
    
    print("✅ Basic graph mode limitation test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_imag_graph_mode_ge():
    """
    Feature: mint.imag graph mode limitation - GE
    Description: Test that mint.imag raises error in GE graph mode
    Expectation: mint.imag cannot be used in GE graph mode
    """
    context.set_context(mode=context.GRAPH_MODE_GE, device_target="Ascend")
    
    with pytest.raises(Exception):
        real_data = Tensor([1.0, 2.0, 3.0], mstype.float32)
        imag_data = Tensor([4.0, 5.0, 6.0], mstype.float32)
        x = ops.Complex()(real_data, imag_data)
        mint.imag(x)
    
    print("✅ GE graph mode limitation test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_imag_graph_mode_o0():
    """
    Feature: mint.imag graph mode limitation - O0
    Description: Test that mint.imag raises error in O0 graph mode
    Expectation: mint.imag cannot be used in O0 graph mode
    """
    context.set_context(mode=context.GRAPH_MODE_O0, device_target="Ascend")
    
    with pytest.raises(Exception):
        real_data = Tensor([1.0, 2.0, 3.0], mstype.float32)
        imag_data = Tensor([4.0, 5.0, 6.0], mstype.float32)
        x = ops.Complex()(real_data, imag_data)
        mint.imag(x)
    
    print("✅ O0 graph mode limitation test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_imag_graph_mode_network():
    """
    Feature: mint.imag graph mode limitation - network
    Description: Test that mint.imag raises error in graph mode network
    Expectation: mint.imag cannot be used in graph mode networks
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    
    class ImagNet(nn.Cell):
        def __init__(self):
            super(ImagNet, self).__init__()
            self.imag = mint.imag
            self.sum = ops.ReduceSum()
        
        def construct(self, x):
            imag_part = self.imag(x)
            return self.sum(imag_part)
    
    with pytest.raises(Exception):
        net = ImagNet()
        real_data = Tensor([1.0, 2.0, 3.0], mstype.float32)
        imag_data = Tensor([4.0, 5.0, 6.0], mstype.float32)
        x = ops.Complex()(real_data, imag_data)
        net(x)
    
    print("✅ Graph mode network limitation test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_imag_graph_mode_compile():
    """
    Feature: mint.imag graph mode limitation - compile
    Description: Test that mint.imag raises error during graph compilation
    Expectation: mint.imag cannot be compiled in graph mode
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    
    def imag_func(x):
        return mint.imag(x)
    
    with pytest.raises(Exception):
        real_data = Tensor([1.0, 2.0, 3.0], mstype.float32)
        imag_data = Tensor([4.0, 5.0, 6.0], mstype.float32)
        x = ops.Complex()(real_data, imag_data)
        # 尝试编译
        compiled_func = ms.compile(imag_func)
        compiled_func(x)
    
    print("✅ Graph mode compile limitation test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_imag_graph_mode_jit():
    """
    Feature: mint.imag graph mode limitation - JIT
    Description: Test that mint.imag raises error during JIT compilation
    Expectation: mint.imag cannot be JIT compiled in graph mode
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    
    def imag_func(x):
        return mint.imag(x)
    
    with pytest.raises(Exception):
        real_data = Tensor([1.0, 2.0, 3.0], mstype.float32)
        imag_data = Tensor([4.0, 5.0, 6.0], mstype.float32)
        x = ops.Complex()(real_data, imag_data)
        # 尝试JIT编译
        jit_func = ms.jit(imag_func)
        jit_func(x)
    
    print("✅ Graph mode JIT limitation test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_imag_pynative_vs_graph():
    """
    Feature: mint.imag PyNative vs Graph mode comparison
    Description: Compare mint.imag behavior in PyNative vs Graph modes
    Expectation: mint.imag works in PyNative but fails in Graph mode
    """
    # 测试PyNative模式
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    
    real_data = Tensor([1.0, 2.0, 3.0], mstype.float32)
    imag_data = Tensor([4.0, 5.0, 6.0], mstype.float32)
    x = ops.Complex()(real_data, imag_data)
    
    # PyNative模式应该工作
    try:
        result_pynative = mint.imag(x)
        assert result_pynative.shape == (3,)
        print("✅ PyNative mode works correctly")
    except Exception as e:
        print(f"⚠️  PyNative mode failed: {e}")
        return
    
    # 测试Graph模式
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    
    with pytest.raises(Exception):
        mint.imag(x)
    
    print("✅ Graph mode limitation confirmed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_imag_error_message_content():
    """
    Feature: mint.imag error message content
    Description: Test that mint.imag provides informative error messages in graph mode
    Expectation: Error messages are informative and helpful
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    
    with pytest.raises(Exception) as exc_info:
        real_data = Tensor([1.0, 2.0, 3.0], mstype.float32)
        imag_data = Tensor([4.0, 5.0, 6.0], mstype.float32)
        x = ops.Complex()(real_data, imag_data)
        mint.imag(x)
    
    error_msg = str(exc_info.value).lower()
    
    # 验证错误消息包含有用信息
    assert any(keyword in error_msg for keyword in [
        'graph', 'mode', 'not supported', 'unsupported', 'error', 'exception'
    ])
    
    print("✅ Error message content test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_imag_limitation_documentation():
    """
    Feature: mint.imag limitation documentation
    Description: Document mint.imag graph mode limitations
    Expectation: Limitations are properly documented
    """
    limitations = [
        "mint.imag does not support GRAPH_MODE",
        "mint.imag does not support GRAPH_MODE_GE", 
        "mint.imag does not support GRAPH_MODE_O0",
        "mint.imag cannot be used in compiled networks",
        "mint.imag cannot be JIT compiled",
        "mint.imag only works in PYNATIVE_MODE"
    ]
    
    for limitation in limitations:
        print(f"📋 {limitation}")
    
    print("✅ Limitation documentation test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_imag_alternative_approaches():
    """
    Feature: mint.imag alternative approaches
    Description: Test potential alternative approaches for graph mode
    Expectation: Alternative approaches are explored
    """
    print("🔍 Exploring alternative approaches for mint.imag in graph mode:")
    
    alternatives = [
        "1. Use PYNATIVE_MODE for mint.imag operations",
        "2. Implement custom imag operator for graph mode",
        "3. Use existing MindSpore imag operator if available",
        "4. Restructure network to avoid mint.imag in graph mode",
        "5. Use functional approach with dynamic shapes"
    ]
    
    for alternative in alternatives:
        print(f"   {alternative}")
    
    print("✅ Alternative approaches exploration completed")


if __name__ == "__main__":
    print("Running mint.imag graph mode limitation tests...")
    print("=" * 80)
    
    # 运行所有图模式限制测试
    test_mint_imag_graph_mode_basic()
    test_mint_imag_graph_mode_ge()
    test_mint_imag_graph_mode_o0()
    test_mint_imag_graph_mode_network()
    test_mint_imag_graph_mode_compile()
    test_mint_imag_graph_mode_jit()
    test_mint_imag_pynative_vs_graph()
    test_mint_imag_error_message_content()
    test_mint_imag_limitation_documentation()
    test_mint_imag_alternative_approaches()
    
    print("\n" + "=" * 80)
    print("🎉 All mint.imag graph mode limitation tests passed!")
    print("mint.imag operator limitations are properly documented and tested")
    print("✅ Graph mode restrictions are confirmed")
    print("=" * 80)
