mindspore.mint.mul
===========================

.. py:function:: mindspore.mint.mul(input, other)

    将 `other` 与 `input` 相乘。

    .. math::

        out_{i} = input_{i} \times other_{i}

    .. note::
        - 当两个输入shape不同时，它们必须能够广播到一个共同的shape。
        - 两个输入支持隐式类型转换。

    参数：
        - **input** (Union[Tensor, number.Number, bool]) - 第一个输入。
        - **other** (Union[Tensor, number.Number, bool]) - 第二个输入。

    返回：
        Tensor
