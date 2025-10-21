mindspore.mint.bitwise_and
=============================

.. py:function:: mindspore.mint.bitwise_and(input, other)

    逐元素对两个输入tensor做与运算。

    .. note::
        参数 `input` 和 `other` 支持隐式类型转换、类型提升。

    .. math::
        out_i = input_{i} \mid other_{i}

    参数：
        - **input** (Tensor) - 第一个输入tensor。
        - **other** (Tensor, Number.number) - 第二个输入tensor或常量。

    返回：
        Tensor
