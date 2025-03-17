mindspore.ops.slice_scatter
===========================

.. py:function:: mindspore.ops.slice_scatter(input, src, axis=0, start=None, end=None, step=1)

    沿指定轴将源tensor嵌入到切片后的目标tensor。

    参数：
        - **input** (Tensor) - 目标tensor。
        - **src** (Tensor) - 源tensor。
        - **axis** (int，可选) - 要切片的 `input` 的维度。默认 ``0`` 。
        - **start** (int，可选) - 在指定维度中切片的开始索引。默认 ``None`` ， `start` 为 ``0`` 。
        - **end** (int，可选) - 在指定维度中切片的结束索引。默认 ``None`` ， `end` 是 `input` 在指定维度的长度。
        - **step** (int，可选) - 步长。默认 ``1`` 。

    返回：
        Tensor
