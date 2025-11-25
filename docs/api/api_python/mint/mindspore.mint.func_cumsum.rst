mindspore.mint.cumsum
======================

.. py:function:: mindspore.mint.cumsum(input, dim, dtype=None)

    计算输入tensor `input` 沿维度 `dim` 的累积和。

    .. math::
        y_i = x_1 + x_2 + x_3 + ... + x_i

    参数：
        - **input** (Tensor) - 输入tensor。
        - **dim** (int) - 累积和计算的维度。
        - **dtype** (:class:`mindspore.dtype`, 可选) - 指定输出的数据类型。如果不为None，则输入会转化为 `dtype`，防止数值溢出；如果为None，则输出和输入的数据类型一致。默认 ``None`` 。

    返回：
        Tensor，和输入tensor的shape相同。

    异常：
        - **ValueError** - 如果 `dim` 超出范围。
