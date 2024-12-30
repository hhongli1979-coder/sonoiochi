mindspore.mint.cumprod
======================

.. py:function:: mindspore.mint.cumprod(input, dim, dtype=None)

    计算输入Tensor `input` 沿轴 `dim` 的累计积。
    例如，如果 `input` 是大小为N的向量，则结果也将是大小为N的向量（带有元素）。

    .. math::
        y_i = x_1 * x_2 * x_3 * ... * x_i

    参数：
        - **input** (Tensor) - 输入Tensor，shpae为 :math:`(N,*)` ，其中 :math:`*` 表示任何额外的维度。
        - **dim** (int) - 累积和计算的轴。只允许常量值。
        - **dtype** (:class:`mindspore.dtype`, 可选) - 输出数据类型。如果不为None，则输入会转化为 `dtype`。这有利于防止数值溢出。如果为None，则输出和输入的数据类型一致。默认值： ``None`` 。

    返回：
        Tensor，和输入Tensor的shape相同。

    异常：
        - **TypeError** - 如果 `dim` 不是 int。
        - **TypeError** - 如果 `dtype` 无法进行转换。
        - **ValueError** - 如果 `dim` 是 None。
