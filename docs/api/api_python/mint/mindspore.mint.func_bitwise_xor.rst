mindspore.mint.bitwise_xor
=============================

.. py:function:: mindspore.mint.bitwise_xor(input, other)

    逐元素执行两个tensor的异或运算。

    .. math::
        out_i = input_{i} \oplus other_{i}

    .. note::
       参数 `input` 和 `other` 支持隐式类型转换、类型提升。

    参数：
        - **input** (Tensor) - 第一个输入tensor。
        - **other** (Tensor) - 第二个输入tensor。

    返回：
        Tensor

