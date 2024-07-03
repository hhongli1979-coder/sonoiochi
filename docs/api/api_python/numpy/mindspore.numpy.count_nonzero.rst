mindspore.numpy.count_nonzero
=============================

.. py:function:: mindspore.numpy.count_nonzero(x, axis=None, keepdims=False)

    计算Tensor `x` 中的非零值数量。

    参数：
        - **x** (Tensor) - 需要统计非零值数量的Tensor。
        - **axis** (Union[int,tuple], 可选) - axis或元素为axis的tuple。 默认值为 `None`，意味着沿着展开的 `x` 计算非零值数量。 默认值： `None` 。
        - **keepdims** (bool, 可选) - 如果设置为 `True` ，计数的 `axis` 将作为size为1的维度保留在结果中。使用此选项，结果将正确地广播到 `x`。 默认值： `False` 。

    返回：
        Tensor， 表示 `x` 沿 `axis` 的非零值数量。 否则，返回 `x` 中非零值的总数。

    异常：
        - **TypeError** - 如果 `axis` 不是int或tuple。
        - **ValueError** - 如果 `aixs` 不在范围[-x.ndim, x.ndim]内。
