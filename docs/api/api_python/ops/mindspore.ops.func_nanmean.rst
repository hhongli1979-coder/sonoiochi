mindspore.ops.nanmean
=====================

.. py:function:: mindspore.ops.nanmean(input, axis=None, keepdims=False, *, dtype=None)

    忽略NaN值，按指定轴计算输入tensor的平均值。如果指定轴中的所有元素都是NaN，则结果将是NaN。

    参数：
        - **input** (Tensor) - 输入tensor。
        - **axis** (int, 可选) - 求平均值的轴。默认 ``None`` ，所有轴求平均值。
        - **keepdims** (bool, 可选) - 输出tensor是否保留维度。默认 ``False`` ，不保留。

    关键字参数：
        - **dtype** (:class:`mindspore.dtype`, 可选) - 输出tensor的类型。默认 ``None`` ，输出tensor的类型和输入一致。

    返回：
        Tensor
