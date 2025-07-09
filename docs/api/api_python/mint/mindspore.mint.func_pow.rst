mindspore.mint.pow
==================

.. py:function:: mindspore.mint.pow(input, exponent)

    计算 `input` 中每个元素的 `exponent` 次幂。

    当 `exponent` 是tensor时， `input` 和 `exponent` 的shape必须是可广播的。

    .. math::

        out_{i} = input_{i} ^{ exponent_{i}}


    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **input** (Union[Tensor, Number]) - 第一个输入。
        - **exponent** (Union[Tensor, Number]) - 第二个输入。

    返回：
        Tensor
