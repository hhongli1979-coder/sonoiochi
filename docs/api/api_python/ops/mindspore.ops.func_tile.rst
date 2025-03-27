mindspore.ops.tile
===================

.. py:function:: mindspore.ops.tile(input, dims)

    通过复制输入tensor来创建新的tensor。
    假设 `dims` 的长度为 `d` ， `input` 的维度为 `input.dim` ，那么：

        - 如果 `input.dim = d` ，输出tensor的shape将由 `dims` 和 `input` 相应位置的shape相乘，即 `input.shape[i] * dims[i]` 。
        - 如果 `input.dim < d` ，在 `input` 的shape的前面填充1，直到它们的长度一致。例如，当 `input` 的shape为(2, 2, 2, 2)， `dims` 为(2, 2)，那么 `dims` 将会被视为(1, 1, 2, 2)。
        - 如果 `input.dim > d` ，在 `dims` 的前面填充1，直到它们的长度一致。例如，当 `input` 的shape为(2, 2)， `dims` 为(2, 2, 2, 2)，那么 `input` 将会被视为(1, 1, 2, 2)。

    .. note::
        在Ascend平台上， `dims` 参数的个数不大于8，当前不支持超过4个维度同时做被复制的场景。

    参数：
        - **input** (Tensor) - 需要被复制的tensor。
        - **dims** (tuple[int]) - 复制次数。

    返回：
        Tensor