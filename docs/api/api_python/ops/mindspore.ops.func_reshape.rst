mindspore.ops.reshape
======================

.. py:function:: mindspore.ops.reshape(input, shape)

    基于给定的 `shape` ，对输入tensor进行重新排列。

    参数：
        - **input** (Tensor) - tensor的 `shape` 为 :math:`(x_1, x_2, ..., x_R)` 。
        - **shape** (Union[tuple[int], list[int], Tensor[int]]) - 如果 `shape` 是list或者tuple，其元素需为整数，
          并且只支持常量值。如果 `shape` 是张量，则其数据类型为int32或者int64，并且只支持一维张量。
           `shape` 中的-1表示该维度值是从其他维度和 `input` 的维度推断出来的，因此 `shape` 最多包含一个-1。
          兼容支持list和Tensor类型输入，但是不推荐使用。

    返回：
        Tensor，若给定的 `shape` 中不包含-1, 则输出 `shape` 为 :math:`(y_1, y_2, ..., y_S)` 。若给定的 `shape` 中第 `k` 个位置\
        为-1，则输出 `shape` 为 :math:`(y_1, ..., y_{k-1}, \frac{\prod_{i=1}^{R}x_{i}}{y_1\times ...\times y_{k-1}\times
        y_{k+1}\times...\times y_S} , y_{k+1},..., y_S)`。
