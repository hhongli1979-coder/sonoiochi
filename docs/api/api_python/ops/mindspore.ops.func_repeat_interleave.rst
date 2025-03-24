mindspore.ops.repeat_interleave
================================

.. py:function:: mindspore.ops.repeat_interleave(input, repeats, axis=None)

    沿指定轴重复Tensor的元素，类似 :func:`mindspore.numpy.repeat`。

    参数：
        - **input** (Tensor) - 输入tensor。
        - **repeats** (Union[int, tuple, list, Tensor]) - 指定复制次数，为正数。
        - **axis** (int，可选) - 指定复制轴，默认 ``None`` 。如果为 ``None`` ，输入Tensor会被展平并且输出结果也会被展平。

    返回：
        Tensor
