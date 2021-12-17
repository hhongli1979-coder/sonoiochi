mindspore.ops.Greater
=====================

.. py:class:: mindspore.ops.Greater()

    按元素比较输入参数 :math:`x,y` 的值，输出结果为bool值。

    .. math::
        out_{i} =\begin{cases}
            & \text{True,    if } x_{i}>y_{i} \\
            & \text{False,   if } x_{i}<=y_{i}
            \end{cases}

    .. note::
        输入 `x` 和 `y` 遵循隐式类型转换规则，使数据类型保持一致。
        输入必须是两个Tensor，或一个Tensor和一个Scalar。
        当输入是两个Tensor时，它们的数据类型不能同时是bool，并保证其shape可以广播。
        当输入是一个Tensor和一个Scalar时，Scalar只能是一个常数。
        支持广播。
        如果需要进行广播，首先将输入都转成Tensor，向维度最长的Tensor看齐，维度不足则填充第0维为1直至两个Tensor的维度相等，之后如果两个Tensor在某一维度上不一致，
        但是其中一个Tensor的该维度为1，则该维度为1的Tensor将被拉伸以匹配另一个Tensor对应维度的形状，这样之后仍有某一维度不一致，则无法广播，并报错。

    **输入：**

    - **x** (Union[Tensor, Numeric, bool]) - 第一个输入，是一个`Numeric <https://www.mindspore.cn/docs/api/en/master/api_python/mindspore.html#mindspore.dtype>`_、bool值或数据类型为Numeric、bool的Tensor。
    - **y** (Union[Tensor, Numeric, bool]) - 第二个输入，当第一个输入是Tensor时，第二个输入应该是一个Numeric或bool值，或数据类型为Numeric或bool的Tensor，反过来，当第一个输入不是Tensor时，第二个输入必须是数据类型为Numeric或bool的Tensor。

    **输出：**

    Tensor，shape与广播后的shape相同，数据类型为bool。

    **异常：**

    **TypeError** - `x` 和 `y` 都不是Tensor。

    **支持平台：**

    ``Ascend`` ``GPU`` ``CPU``

    **样例：**

    >>> x = Tensor(np.array([1, 2, 3]), mindspore.int32)
    >>> y = Tensor(np.array([1, 1, 4]), mindspore.int32)
    >>> greater = ops.Greater()
    >>> output = greater(x, y)
    >>> print(output)
    [False  True False]
    