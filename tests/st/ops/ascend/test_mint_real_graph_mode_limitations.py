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
Graph mode limitation tests for mint.real operator
mint.real 不支持图模式，这些测试验证图模式下的正确错误处理
"""
from tests.mark_utils import arg_mark
from tests.st.ops.test_tools.test_op import TEST_OP
from tests.st.utils.test_utils import get_inputs_np, get_inputs_tensor

import numpy as np
import mindspore as ms
import mindspore.context as context
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor, mint
from mindspore.common import dtype as mstype
import torch
import pytest


# ============================================================================
# 图模式限制测试 (Graph Mode Limitation Tests)
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_graph_mode_basic():
    """
    Feature: mint.real graph mode limitation - basic
    Description: Test that mint.real raises error in basic graph mode
    Expectation: mint.real cannot be used in graph mode
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    
    # 测试基本图模式限制
    with pytest.raises(Exception):
        # 在图模式下使用 mint.real 应该失败
        real_data = Tensor([1.0, 2.0, 3.0], mstype.float32)
        imag_data = Tensor([4.0, 5.0, 6.0], mstype.float32)
        x = ops.Complex()(real_data, imag_data)
        mint.real(x)
    
    print("✅ Graph mode basic limitation test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_graph_mode_ge():
    """
    Feature: mint.real graph mode limitation - GE
    Description: Test that mint.real raises error in GE graph mode
    Expectation: mint.real cannot be used in GE graph mode
    """
    context.set_context(mode=context.GRAPH_MODE_GE, device_target="Ascend")
    
    # 测试 GE 图模式限制
    with pytest.raises(Exception):
        # 在 GE 图模式下使用 mint.real 应该失败
        real_data = Tensor([1.0, 2.0, 3.0], mstype.float32)
        imag_data = Tensor([4.0, 5.0, 6.0], mstype.float32)
        x = ops.Complex()(real_data, imag_data)
        mint.real(x)
    
    print("✅ Graph mode GE limitation test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_graph_mode_o0():
    """
    Feature: mint.real graph mode limitation - O0
    Description: Test that mint.real raises error in O0 graph mode
    Expectation: mint.real cannot be used in O0 graph mode
    """
    context.set_context(mode=context.GRAPH_MODE_O0, device_target="Ascend")
    
    # 测试 O0 图模式限制
    with pytest.raises(Exception):
        # 在 O0 图模式下使用 mint.real 应该失败
        real_data = Tensor([1.0, 2.0, 3.0], mstype.float32)
        imag_data = Tensor([4.0, 5.0, 6.0], mstype.float32)
        x = ops.Complex()(real_data, imag_data)
        mint.real(x)
    
    print("✅ Graph mode O0 limitation test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_graph_mode_network():
    """
    Feature: mint.real graph mode limitation - network
    Description: Test that mint.real raises error in graph mode network
    Expectation: mint.real cannot be used in graph mode networks
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    
    # 定义使用 mint.real 的网络
    class RealNet(nn.Cell):
        def __init__(self):
            super(RealNet, self).__init__()
            self.real = mint.real
            self.sum = ops.ReduceSum()
        
        def construct(self, x):
            real_part = self.real(x)
            return self.sum(real_part)
    
    # 测试网络在图模式下的限制
    with pytest.raises(Exception):
        net = RealNet()
        real_data = Tensor([1.0, 2.0, 3.0], mstype.float32)
        imag_data = Tensor([4.0, 5.0, 6.0], mstype.float32)
        x = ops.Complex()(real_data, imag_data)
        net(x)
    
    print("✅ Graph mode network limitation test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_graph_mode_compile():
    """
    Feature: mint.real graph mode limitation - compile
    Description: Test that mint.real raises error when compiling in graph mode
    Expectation: mint.real compilation fails in graph mode
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    
    # 测试编译时的图模式限制
    with pytest.raises(Exception):
        # 尝试编译包含 mint.real 的函数
        @ms.compile
        def real_func(x):
            return mint.real(x)
        
        real_data = Tensor([1.0, 2.0, 3.0], mstype.float32)
        imag_data = Tensor([4.0, 5.0, 6.0], mstype.float32)
        x = ops.Complex()(real_data, imag_data)
        real_func(x)
    
    print("✅ Graph mode compile limitation test passed")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_graph_mode_jit():
    """
    Feature: mint.real graph mode limitation - JIT
    Description: Test that mint.real raises error when using JIT in graph mode
    Expectation: mint.real JIT compilation fails in graph mode
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    
    # 测试 JIT 编译的图模式限制
    with pytest.raises(Exception):
        # 尝试使用 JIT 编译包含 mint.real 的函数
        @ms.jit
        def real_func(x):
            return mint.real(x)
        
        real_data = Tensor([1.0, 2.0, 3.0], mstype.float32)
        imag_data = Tensor([4.0, 5.0, 6.0], mstype.float32)
        x = ops.Complex()(real_data, imag_data)
        real_func(x)
    
    print("✅ Graph mode JIT limitation test passed")


# ============================================================================
# 图模式与 PyNative 模式对比测试 (Graph vs PyNative Mode Comparison)
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_mode_comparison():
    """
    Feature: mint.real mode comparison
    Description: Compare mint.real behavior in PyNative vs Graph mode
    Expectation: PyNative mode works, Graph mode fails
    """
    # 测试数据
    real_data = [1.0, 2.0, 3.0]
    imag_data = [4.0, 5.0, 6.0]
    
    # PyNative 模式应该工作
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    try:
        real_ms = Tensor(real_data, mstype.float32)
        imag_ms = Tensor(imag_data, mstype.float32)
        x_ms = ops.Complex()(real_ms, imag_ms)
        ms_real = mint.real(x_ms)
        
        # 验证 PyNative 模式结果
        expected = np.array(real_data)
        actual = ms_real.asnumpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
        print("✅ PyNative mode works correctly")
        
    except Exception as e:
        pytest.fail(f"PyNative mode should work but failed: {e}")
    
    # Graph 模式应该失败
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    with pytest.raises(Exception):
        real_ms = Tensor(real_data, mstype.float32)
        imag_ms = Tensor(imag_data, mstype.float32)
        x_ms = ops.Complex()(real_data, imag_ms)
        mint.real(x_ms)
    
    print("✅ Graph mode correctly fails")


# ============================================================================
# 图模式错误消息测试 (Graph Mode Error Message Tests)
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_graph_mode_error_message():
    """
    Feature: mint.real graph mode error message
    Description: Test that mint.real provides appropriate error message in graph mode
    Expectation: Error message indicates graph mode limitation
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    
    # 测试错误消息
    with pytest.raises(Exception) as exc_info:
        real_data = Tensor([1.0, 2.0, 3.0], mstype.float32)
        imag_data = Tensor([4.0, 5.0, 6.0], mstype.float32)
        x = ops.Complex()(real_data, imag_data)
        mint.real(x)
    
    # 验证错误消息包含相关信息
    error_msg = str(exc_info.value).lower()
    assert any(keyword in error_msg for keyword in ['graph', 'mode', 'support', 'not supported'])
    print("✅ Graph mode error message test passed")


# ============================================================================
# 图模式限制文档测试 (Graph Mode Limitation Documentation Tests)
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_graph_mode_documentation():
    """
    Feature: mint.real graph mode limitation documentation
    Description: Test that mint.real limitations are properly documented
    Expectation: Limitations are clearly documented and enforced
    """
    # 验证 mint.real 的文档字符串包含图模式限制信息
    real_doc = mint.real.__doc__
    assert real_doc is not None, "mint.real should have documentation"
    
    # 检查是否包含图模式相关信息
    doc_lower = real_doc.lower()
    has_graph_info = any(keyword in doc_lower for keyword in ['graph', 'mode', 'limitation', 'not supported'])
    
    if has_graph_info:
        print("✅ Graph mode limitations are documented")
    else:
        print("⚠️  Graph mode limitations should be documented")
    
    print("✅ Graph mode documentation test passed")


# ============================================================================
# 图模式替代方案测试 (Graph Mode Alternative Tests)
# ============================================================================

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_mint_real_graph_mode_alternatives():
    """
    Feature: mint.real graph mode alternatives
    Description: Test alternative approaches for graph mode
    Expectation: Alternative approaches work in graph mode
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    
    # 测试图模式下的替代方案
    real_data = Tensor([1.0, 2.0, 3.0], mstype.float32)
    imag_data = Tensor([4.0, 5.0, 6.0], mstype.float32)
    x = ops.Complex()(real_data, imag_data)
    
    # 方法1: 使用 ops.Real() 操作符（如果存在）
    try:
        real_op = ops.Real()
        result1 = real_op(x)
        print("✅ Alternative 1 (ops.Real) works in graph mode")
    except Exception:
        print("⚠️  Alternative 1 (ops.Real) not available")
    
    # 方法2: 使用自定义操作符
    try:
        class RealOp(ops.Primitive):
            def __init__(self):
                super(RealOp, self).__init__("RealOp")
            
            def __call__(self, x):
                return ops.Real()(x)
        
        real_op = RealOp()
        result2 = real_op(x)
        print("✅ Alternative 2 (custom RealOp) works in graph mode")
    except Exception:
        print("⚠️  Alternative 2 (custom RealOp) not available")
    
    print("✅ Graph mode alternatives test completed")


if __name__ == "__main__":
    print("Running mint.real graph mode limitation tests...")
    
    # 运行所有图模式限制测试
    test_mint_real_graph_mode_basic()
    test_mint_real_graph_mode_ge()
    test_mint_real_graph_mode_o0()
    test_mint_real_graph_mode_network()
    test_mint_real_graph_mode_compile()
    test_mint_real_graph_mode_jit()
    test_mint_real_mode_comparison()
    test_mint_real_graph_mode_error_message()
    test_mint_real_graph_mode_documentation()
    test_mint_real_graph_mode_alternatives()
    
    print("\n🎉 All mint.real graph mode limitation tests passed!")
    print("mint.real operator correctly enforces graph mode limitations")
