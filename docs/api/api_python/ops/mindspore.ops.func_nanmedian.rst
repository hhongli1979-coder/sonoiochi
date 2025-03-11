mindspore.ops.nanmedian
=======================

.. py:function:: mindspore.ops.nanmedian(input, axis=-1, keepdims=False)

    忽略NaN值，按指定轴计算输入tensor的中值和索引。如果指定轴中的所有元素都是NaN，则结果将是NaN。

    .. warning::
        如果 `input` 的中值不唯一，则 `indices` 不一定包含第一个出现的中值。

    参数：
        - **input** (Tensor) - 计算中值和索引的输入Tensor。
        - **axis** (int, 可选) - 求中值和索引的轴。默认 ``-1`` 。
        - **keepdims** (bool, 可选) - 输出tensor是否保持维度。默认 ``False`` 。

    返回：
        - **y** (Tensor) - 中值，数据类型与 `input` 相同。
        - **indices** (bool) - 中值索引。数据类型为int64。
