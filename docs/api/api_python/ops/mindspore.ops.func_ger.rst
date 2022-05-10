mindspore.ops.ger
========================

.. py:function:: mindspore.ops.ger(x1, x2)

    `x1` 和 `x2` 的Ger乘积。计算两个一维向量的外积。如果 `x1` 是形状为 :math:`(m,)` 的一维张量，`x2` 是形状为 :math:`(n,)` 的一维张量，那么输出就是一个形状为 :math:`(m*n)` 的张量。

    **参数：**

    - **x1** (Tensor) - 一维输入张量，数据类型为float16或float32。
    - **x2** (Tensor) - 一维输入张量，数据类型为float16或float32。

    **返回：**

    Tensor，是一个与 `x1` 相同数据类型的输出矩阵。当 `x1` 是形状为 :math:`(m,)` ， `x2` 形状为 :math:`(n,)` ，那么输出形状为 :math:`(m*n)` 。

    **异常：**

    - **TypeError** - `x1` 或 `x2` 不是Tensor。
    - **RuntimeError** - 输入的 `x1` 与 `x2` 数据类型不是float16或float32。
    - **RuntimeError** - 输入的 `x1` 与 `x2` 不是一维张量。
