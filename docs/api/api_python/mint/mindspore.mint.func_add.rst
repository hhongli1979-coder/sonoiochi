mindspore.mint.add
===========================

.. py:function:: mindspore.mint.add(input, other, *, alpha=1) -> Tensor

    对 `other` 缩放 `scalar` 后与 `input` 相加。

    .. math::

        out_{i} = input_{i} + alpha \times other_{i}

    .. note::
        - 当两个输入shape不同时，
          它们必须能够广播到一个共同的shape。
        - 两个输入和 `alpha` 支持隐式类型转换。

    参数：
        - **input** (Union[Tensor, number.Number, bool]) - 第一个输入。
        - **other** (Union[Tensor, number.Number, bool]) - 第二个输入。

    关键字参数：
        - **alpha** (number.Number，可选) - 应用于 `other` 的缩放因子，默认 ``1``。

    返回：
        Tensor
