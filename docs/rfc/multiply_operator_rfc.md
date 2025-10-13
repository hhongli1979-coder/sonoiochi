### 🚀 背景描述

Background
为 MindSpore 引入并完善乘法符号（*）/ Mul 算子的设计、实现与混合精度支持，包括编译期常量折叠（Constant Folding）的混合精度支持。

Benchmark
PyTorch 对标接口：
- torch operator * → Tensor
- mindspore operator * → Tensor

MindSpore 目标：
- *符号，`Tensor * Tensor` 实现与混合精度支持，包括编译期常量折叠（Constant Folding）的混合精度支持。

参数说明
- input(Tensor)、other(Tensor)：输入 Tensor，数据类型遵循 PromoteType 规则支持：float16、float32、float64、int8、int16、int32、int64、uint8、bfloat16、bool（以及部分设备对 complex64/complex128 的支持）。

输出说明
- Tensor：与广播后形状一致（运行期），元素逐对相乘的结果。常量折叠阶段当前仅在两输入 shape 完全一致时生效（不考虑广播/标量场景）。


Task
=====================================乘法（Mul / *）============================================
|序号|任务项                |任务子项         |状态（新增/修改/无变更/不涉及）|新增/变更说明                                           |
|----|---------------------|-----------------|-------------------------------|--------------------------------------------------------|
|1   |接口基本功能          |Primitive        |无变更                         |沿用 `Mul` 原语                                         |
|    |                     |functional       |无变更                         |沿用 `ops.mul`                                          |
|    |                     |tensor           |无变更                         |沿用 `Tensor.__mul__` / `*` 重载                         |
|2   |kernel与混合精度      |CPU              |修改                           |CPU 内核支持异类型输入（PromoteType）                   |
|    |                     |GPU              |不涉及                         |保持既有，实现一致性由后续排期                         |
|    |                     |Ascend           |不涉及                         |保持既有，实现一致性由后续排期                         |
|3   |Constant Folding      |infer frontend   |修改                           |支持混合精度同形常量折叠；不考虑广播/标量               |
|4   |支持动态Shape         |动态Shape         |无变更                         |运行期广播支持动态维度；常量折叠需 shape/value 已知     |
|    |                     |动态Rank         |无变更                         |同上                                                    |
|5   |支持反向              |bprop函数         |无变更                         |沿用现有 Mul 反向：dy*x2 与 dy*x1                       |
|6   |资料补齐              |API映射/文档      |新增                           |中文/英文 API 注释与混合精度说明                        |
|7   |性能优化              |CPU              |修改                           |同形/标量（运行期）优先路径、并行切分、NNACL 向量实现    |
|8   |一致性差异            |广播/类型提升     |无变更                         |与 PyTorch 对齐（运行期广播、PromoteType 规则）         |


### 设计思路

1. yaml/dispatch 分发（保持现状，强调混合精度）
- 运算名：Mul
- MindSpore 前端调度：由 op yaml 与 api_def（Tensor 运算）分发，Python 层同时支持 `ops.mul` 与 `Tensor.__mul__`。
- 运行期广播：由后端内核负责（见 CPU 内核）。
- 类型提升：复用 `mindspore/ops/ops_utils/op_utils.h` 中 `PromoteType(TypeId a, TypeId b, op_name)`。

2. Primitive 原语
- 继续使用自动生成的 `Mul` 原语（无新增字段）。
- 语义：元素级乘法。

3. functional 与 Tensor 接口
- functional：`mint.mul(x, y)`；
- Tensor：`x * y`（`__mul__` 重载）与 `x.mul(y)`（若存在）；
- 限制：与 MindSpore 现有二元算子一致，不引入新的 Python 语义差异。

4. 编译期常量折叠（Constant Folding）
- 位置：`mindspore/ops/infer/ops_frontend_func_impl/mul.cc`
- 触发条件：
  - 两个输入值均为已知常量（非 ValueAny）；
  - shape 已知且两输入 shape 完全一致；
  - 类型提升采用 `PromoteType`，但实现侧为性能与简洁，选取“等形输入 + 统一结果类型”的实现路径；
  - 当前不考虑标量/广播的常折（运行期由后端完成）。
- 计算实现：
  - 先确定输出类型 out_type = PromoteType(t1, t2, "Mul")；
  - 按 out_type 分发到模板计算，逐元素：`out[i] = static_cast<OUT_T>(x1[i]) * static_cast<OUT_T>(x2[i])`；
  - bool 类型返回 `x1[i] && x2[i]`。

5. CPU 内核（Native CPU）
- 参考文件：`mindspore/ops/kernel/cpu/arithmetic_cpu_kernel.cc`
- 语义：支持 Add/Sub/Mul/… 一组算术内核；Mul 的要点：
  - 同形路径：float 类型优先走 NNACL 向量实现（如 `ElementMul`）；
  - 标量/广播路径：事先计算广播索引或使用 BroadcastIterator；
  - 并行：`ParallelLaunchAutoSearch` 按输出 size 切分任务；
  - 类型：依设备/实现，覆盖 float16/32/64、int/uint、bfloat16、bool（以及 complex）等；
  - 混合精度：基于 PromoteType 对输入做统一结果类型运算（需要在注册表覆盖组合或在计算路径做统一转换）。

6. GPU/Ascend 后端
- Ascend本身支持混合精度
- GPU待修改

7. 反向（bprop）
- 规则：设 `z = x * y`、上游梯度 `dz`，则 `dx = dz * y`，`dy = dz * x`；
- MindSpore 已有通用实现，Mul 不需要额外改造。

8. Fallback / Frontend 扩展
- 若某设备/场景暂不支持 Mul 对应组合，可走 fallback 逻辑（与其他二元算子一致）。


### 关键实现点与差异说明

1) 类型提升（PromoteType）
- 位置：`mindspore/ops/ops_utils/op_utils.h`（230-334 行）
- 说明：通过查表方式返回输出类型；
- 约束：若返回 kTypeUnknown，则报错；对 complex 的支持需按设备能力选择性开放。

2) 常量折叠范围裁剪
- 原则：常量折叠只处理“同形 + 值已知”的场景，避免在编译期复刻复杂广播逻辑；
- 运行期仍完全支持广播、标量参与等通用场景。

3) CPU 内核优化
- 同形/标量（运行期）优先路径：复用 NNACL `ElementMul` / `ElementOptMul`；
- 广播：一次性生成索引表或迭代器，减少循环内判断；
- 并行：按输出元素数切分，支持大张量高效计算；
- bool：使用 `&&` 作为乘法语义。


### 适配方案与影响面

1. 新增/修改点
- infer 前端：`mul.cc` 增强混合精度的同形常折；
- CPU 内核：在注册与实现上确保 PromoteType 组合可用（必要时统一转换为 OUT_T 运算）。

2. 与其他模块相关性
- 与 Add/Sub 等算术类共用基础设施（广播、并行、NNACL 向量核）；
- PromoteType 由通用模块提供，保持一致性。

3. 对 geOP/GPU/CPU 流程影响
- 不改变现有图执行流程；
- 常折裁剪仅影响编译期优化范围，不影响运行期结果正确性。


### 测试与验证
- UT：
  - 同形张量（不同 dtype 组合）结果正确性与类型；
  - bool 语义（与 && 等价）正确性；
  - 常量折叠触发/不触发边界；
- ST：
  - 大张量性能（并行切分）
  - 与 PyTorch 对齐的样例覆盖（广播在运行期验证）。


### 附：对标与差异
- 对标 PyTorch：
  - 运行期：广播/类型提升对齐；
  - 编译期：MindSpore 常折范围更收敛（仅同形），但不影响运行期表达力。


