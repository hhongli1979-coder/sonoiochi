mindspore.ops.tile
===================

.. py:function:: mindspore.ops.tile(input, dims)

    通过复制输入tensor来创建新的tensor。

    .. note::
        在Ascend平台上， `dims` 参数的个数不大于8，当前不支持超过4个维度同时做被复制的场景。

    参数：
        - **input** (Tensor) - 需要被复制的tensor。
        - **dims** (tuple[int]) - 复制次数。

    返回：
        Tensor，具有与 `input` 相同的数据类型。假设 `dims` 的长度为 `d` ，`input` 的维度为 `input.dim`。

        - 如果 `input.dim = d` ，将其相应位置的shape相乘，即 `input.shape[i] * dims[i]` 。
        - 如果 `input.dim < d` ，在 `input` 的shape的前面填充1，直到它们的长度一致。例如，当 `input` 的shape为(2, 2, 2, 2)， `dims` 为(2, 2)，那么 `dims` 将会被视为(1, 1, 2, 2)。
        - 如果 `input.dim > d` ，在 `dims` 的前面填充1，直到它们的长度一致。例如，当 `input` 的shape为(2, 2)， `dims` 为(2, 2, 2, 2)，那么 `input` 将会被视为(1, 1, 2, 2)。
