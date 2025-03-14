mindspore.ops.tril
===================

.. py:function:: mindspore.ops.tril(input, diagonal=0)

    返回输入tensor的下三角形部分(包含对角线和下面的元素)，并将其他元素设置为0。

    参数：
        - **input** (Tensor) - 输入tensor，其rank至少为2。
        - **diagonal** (int，可选) - 指定对角线位置，默认 ``0`` 。

    返回：
        Tensor
