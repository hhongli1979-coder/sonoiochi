mindspore.ops.unique_consecutive
================================

.. py:function:: mindspore.ops.unique_consecutive(input, return_inverse=False, return_counts=False, dim=None)

    对输入tensor中连续且重复的元素去重。

    参数：
        - **input** (Tensor) - 输入tensor。
        - **return_inverse** (bool, 可选) - 是否返回输入tensor的元素在输出中的索引。默认 ``False`` 。
        - **return_counts** (bool, 可选) - 是否返回每个去重元素在输入tensor中的计数。默认 ``False`` 。
        - **dim** (int, 可选) - 去重的维度。如果为 ``None`` 则对输入tensor进行展平操作。默认 ``None`` 。

    返回：
        Tensor或由tensor对象组成的tuple(output, idx, counts)。

        - `output` 为去重后的输出。
        - 如果 `return_inverse` 为 ``True`` ，则返回张量 `idx` ，表示输入tensor的元素在输出中的索引。
        - 如果 `return_counts` 为 ``True`` ，则返回张量 `counts` ，表示每个去重元素在输入tensor中的计数。
