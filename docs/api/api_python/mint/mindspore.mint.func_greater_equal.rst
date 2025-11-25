mindspore.mint.greater_equal
==============================

.. py:function:: mindspore.mint.greater_equal(input, other) -> Tensor

    按元素比较输入参数 :math:`input >= other` 的值，输出结果为bool值。

    .. math::
        out_{i} =\begin{cases}
            & \text{True,    if } input_{i}>=other_{i} \\
            & \text{False,   if } input_{i}<other_{i}
            \end{cases}

    .. note::
        - 输入 `input` 和 `other` 遵循隐式类型转换规则，使数据类型保持一致。
        - 输入必须是两个tensor，或一个tensor和一个scalar。
        - 当输入是两个tensor时，它们的数据类型不能同时是bool，并保证其shape可以广播。
        - 当输入是一个tensor和一个scalar时，scalar只能是一个常数。
        - 支持广播。
        - 若输入的tensor可以广播，则会把低维度通过复制该维度的值的方式扩展到另一个输入中对应的高维度。

    参数：
        - **input** (Union[Tensor, Number]) - 第一个输入，是一个number值或数据类型为 `number <https://www.mindspore.cn/docs/zh-CN/master/api_python/mindspore/mindspore.dtype.html#mindspore.dtype>`_ 或 `bool <https://www.mindspore.cn/docs/zh-CN/master/api_python/mindspore/mindspore.dtype.html#mindspore.dtype>`_ 的Tensor。
        - **other** (Union[Tensor, Number]) - 第二个输入，当第一个输入是tensor时，第二个输入应该是一个number值，或数据类型为number或bool的Tensor。当第一个输入是scalar时，第二个输入必须是数据类型为number或bool的Tensor。

    返回：
        Tensor，shape与广播后的shape相同，数据类型为bool。
