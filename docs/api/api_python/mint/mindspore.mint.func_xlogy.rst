mindspore.mint.xlogy
====================

.. py:function:: mindspore.mint.xlogy(input, other) -> Tensor

    计算第一个输入乘以第二个输入的对数。当 `input` 为零时，则返回零。

    .. math::
        out_i = input_{i} * \log({other_{i}})

    .. note::
        - 支持隐式类型转换。
        - `input` 和 `other` 至少有一个输入是tensor。当输入是两个tensor时，它们的shape可以广播。

    参数：
        - **input** (Union[Tensor, numbers.Number, bool]) - 第一个输入。
        - **other** (Union[Tensor, numbers.Number, bool]) - 第二个输入。

    返回：
        Tensor
