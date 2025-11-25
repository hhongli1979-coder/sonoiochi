mindspore.mint.amin
========================

.. py:function:: mindspore.mint.amin(input, dim=(), keepdim=False)

    计算输入 `input` 中指定 `dim` 维度上所有元素的最小值，并根据 `keepdim` 参数决定是否保留该维度。

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **input** (Tensor) - 输入tensor。
        - **dim** (Union[int, tuple(int), list(int)], 可选) - 指定计算维度，
          输入为 `()` 时计算所有元素。默认 ``()``。
        - **keepdim** (bool, 可选) - 输出tensor是否保留维度 `dim`。默认 ``False``。

    返回：
        Tensor，数据类型与 `input` 一致，shape根据输入 `dim` 和 `keepdim` 的数值而变化。

        - 如果 `dim` 为 `()`，并且 `keepdim` 为 `False`，则输出为一个零维tensor，表示输入 `input` 中所有元素的最小值。
        - 如果 `dim` 为 `1`，并且 `keepdim` 为 `False`，则输出shape为 :math:`(input.shape[0], input.shape[2], ..., input.shape[n])`。
