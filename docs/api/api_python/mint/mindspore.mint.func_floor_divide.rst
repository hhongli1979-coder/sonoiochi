mindspore.mint.floor_divide
===========================

.. py:function:: mindspore.mint.floor_divide(input, other) -> Tensor

    逐元素计算 `input` 除以 `other` ，并向下取整。

    如果 `input` 和 `other` 数据类型不同，遵循隐式类型转换规则。
    输入必须是两个tensor或一个tensor和一个scalar。
    当输入是两个tensor时，其shape须可以进行广播，并且数据类型不能同时为bool。

    .. math::
        out_{i} = \text{floor}( \frac{input_i}{other_i})

    其中 :math:`floor` 表示Floor算子。有关更多详细信息，请参阅 :class:`mindspore.mint.floor` 算子。

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **input** (Union[Tensor, Number, bool]) - 被除数。
        - **other** (Union[Tensor, Number, bool]) - 除数。

    返回：
        Tensor
