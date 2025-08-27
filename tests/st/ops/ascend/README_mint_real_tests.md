# mint.real 和 mint.imag 接口兼容性测试

## 概述

本目录包含用于验证 `mint.real` 和 `mint.imag` 接口与 `torch.real` 和 `torch.imag` 功能完全一致的测试用例。这些测试确保 MindSpore 的 `mint.real` 和 `mint.imag` 操作符在所有场景下都能产生与 PyTorch 相同的结果。

## 测试文件

### 1. `test_mint_real.py` - 完整测试套件
包含全面的测试用例，覆盖所有可能的场景，用于深度验证接口兼容性。

### 2. `test_mint_real_compatibility.py` - 兼容性测试套件
专注于核心兼容性验证的测试文件，包含所有关键测试场景。

### 3. `test_mint_real_checklist_complete.py` - 完整算子转测checklist测试套件
根据算子转测checklist要求，整合所有必需的测试场景，包含42个检查项目的完整验证，适用于所有后端转测验证。

### 4. `test_mint_real_graph_mode_limitations.py` - 图模式限制测试套件
专门测试 mint.real 不支持图模式的限制，验证图模式下的正确错误处理。

### 5. `run_checklist_tests.py` - 统一checklist测试运行脚本
提供完整的checklist测试运行和结果汇总功能。

## mint.imag 测试文件

### 1. `test_mint_imag_checklist_complete.py` - 完整算子转测checklist测试套件
根据算子转测checklist要求，整合所有必需的测试场景，包含42个检查项目的完整验证，适用于所有后端转测验证。

### 2. `test_mint_imag_graph_mode_limitations.py` - 图模式限制测试套件
专门测试 mint.imag 不支持图模式的限制，验证图模式下的正确错误处理。

### 3. `test_mint_imag_compatibility.py` - 兼容性测试套件
专注于mint.imag与torch.imag的兼容性验证，包含10个测试项目，确保功能完全一致。

### 4. `test_mint_imag.py` - 完整功能测试套件
全面的mint.imag功能测试，包含14个测试项目，覆盖所有可能的使用场景。

### 5. `quick_verify_mint_imag.py` - 快速验证脚本
轻量级快速验证脚本，包含6个核心测试项目，适合开发过程中的快速反馈。

### 6. `run_mint_imag_tests.py` - mint.imag统一测试运行脚本
提供完整的mint.imag测试运行和结果汇总功能。



## 测试覆盖场景

### 基础功能测试
- **基本复数运算**: 测试简单复数的实部提取
- **零值处理**: 测试实部或虚部为零的情况
- **正负值混合**: 测试正负值混合的复数

### 数据类型测试
- **float32 复数**: 单精度复数支持
- **float64 复数**: 双精度复数支持
- **精度验证**: 确保不同精度下的结果一致性

### 张量形状测试
- **1D 张量**: 向量形式的复数
- **2D 张量**: 矩阵形式的复数
- **3D/4D 张量**: 高维张量支持
- **特殊形状**: 单例维度、空张量、零维度张量

### 特殊值处理
- **NaN 值**: 非数字值的处理
- **无穷大**: 正负无穷大的处理
- **混合特殊值**: 多种特殊值的组合处理

### 非复数输入测试
- **实数张量**: 对实数张量应用 real 操作
- **数据类型保持**: 确保输出数据类型与输入一致
- **特殊值实数**: 包含特殊值的实数张量

### 视图属性测试
- **视图行为**: 验证返回的是视图而非副本
- **连续性**: 确保视图的非连续性属性
- **形状保持**: 验证输出形状与输入一致

### 操作兼容性测试
- **激活函数**: ReLU、Sigmoid、Tanh 等
- **数学运算**: 加法、乘法等基本运算
- **形状操作**: Reshape、Transpose、ExpandDims 等

### 梯度计算测试
- **自动微分**: 验证梯度计算的正确性
- **网络集成**: 在神经网络中的使用
- **梯度形状**: 确保梯度形状和类型正确

### 边界情况测试
- **空张量**: 空张量的处理
- **单元素**: 单元素张量的处理
- **极值**: 极大值和极小值的处理

### 性能测试
- **大张量**: 大尺寸张量的性能
- **批处理**: 批量处理的性能
- **时间测量**: 操作执行时间的测量

### 动态形状测试
- **动态维度**: 支持动态形状的张量
- **PyNative模式**: 在PyNative模式下的兼容性
- **不同精度**: 不同精度下的动态形状支持

### 图模式限制测试
- **图模式限制**: 验证 mint.real 不支持图模式
- **错误处理**: 图模式下的正确错误消息
- **替代方案**: 图模式下的替代实现方案

## 运行方法

### 运行 mint.real 测试
```bash
# 在 Ascend 环境下运行
cd tests/st/ops/ascend

# 运行完整checklist测试 (推荐)
python test_mint_real_checklist_complete.py

# 或使用统一运行脚本
python run_checklist_tests.py
```

### 运行 mint.imag 测试
```bash
# 运行完整checklist测试 (推荐)
python test_mint_imag_checklist_complete.py

# 运行兼容性测试
python test_mint_imag_compatibility.py

# 运行完整功能测试
python test_mint_imag.py

# 快速验证 (开发时推荐)
python quick_verify_mint_imag.py

# 或使用统一运行脚本
python run_mint_imag_tests.py
```

### 运行特定测试
```bash
# 使用 pytest 运行特定测试
pytest test_mint_real_compatibility.py::test_mint_real_basic_compatibility -v
pytest test_mint_real_compatibility.py::test_mint_real_special_values -v
```

### 运行完整测试套件
```bash
# 运行完整测试套件
python test_mint_real.py
```

### 运行完整算子转测checklist测试
```bash
# 运行完整算子转测checklist测试 (推荐)
python test_mint_real_checklist_complete.py

# 或使用统一运行脚本
python run_checklist_tests.py
```

### 运行图模式限制测试
```bash
# 运行图模式限制测试
python test_mint_real_graph_mode_limitations.py
```



## 测试环境要求

- **硬件**: Ascend 910 或兼容设备
- **软件**: MindSpore 2.0+ 和 PyTorch 1.8+
- **Python**: Python 3.7+
- **依赖**: numpy, pytest

## 验证标准

### 数值精度
- **float32**: 相对误差 < 1e-5
- **float64**: 相对误差 < 1e-10

### 特殊值处理
- NaN 值的一致性
- 无穷大值的一致性
- 零值处理的一致性

### 张量属性
- 形状完全一致
- 数据类型匹配
- 视图属性正确

### 操作兼容性
- 所有 MindSpore 操作兼容
- 梯度计算正确
- 动态形状支持

## 预期结果

所有测试用例都应该通过，确保 `mint.real` 接口与 `torch.real` 在功能上完全一致。测试通过后，可以确认：

1. **功能一致性**: 所有输入场景下输出结果完全一致
2. **性能兼容**: 性能表现符合预期
3. **生态兼容**: 与 MindSpore 生态系统完全兼容
4. **标准符合**: 符合 PyTorch 接口标准

## 故障排除

### 常见问题
1. **精度不匹配**: 检查数据类型和精度设置
2. **形状不一致**: 验证输入张量的形状
3. **特殊值处理**: 确认 NaN 和 Inf 的处理逻辑
4. **性能问题**: 检查张量大小和内存使用

### 调试建议
- 使用较小的测试数据
- 逐步增加测试复杂度
- 检查中间结果的一致性
- 验证数据类型转换的正确性

## 维护说明

- 定期更新测试用例以覆盖新的使用场景
- 监控 PyTorch 版本更新对接口的影响
- 保持测试用例的时效性和准确性
- 及时修复发现的兼容性问题
