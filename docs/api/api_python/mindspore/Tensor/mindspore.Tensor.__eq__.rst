mindspore.Tensor.__eq__
==================================

.. py:method:: mindspore.Tensor.__eq__(y)

    逐元素计算两个张量的相等性。

    .. math::
        out_i = \begin{cases}
        & \text{ True, if } x_{i} = y_{i} \\
        & \text{ False, if } x_{i} \ne y_{i}
        \end{cases}

    'x' 为当前Tensor。
    'x' 和 'y' 的输入符合隐式类型转换规则，以使数据类型一致。
    输入必须是两个张量或一个张量和一个标量。
    当输入是两个张量时，可以广播它们的形状。
    当输入是一个张量和一个标量时，标量只能是一个常量。

    参数:
        - **x** (Union[Tensor, Number]): 第一个输入是数值型或者一个数据类型是数数值型的张量。
        - **y** (Union[Tensor, Number]): 当第一个输入的数据类型为张量时，第二个输入是数值型或数据类型为数值型的张量。数据类型与第一个输入相同。

    返回:
        张量，形状与广播后的形状相同，数据类型为bool。

    异常:
        - **TypeError** - 'x' 和 'y' 都不是张量。
