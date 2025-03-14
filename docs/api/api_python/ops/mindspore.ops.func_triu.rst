mindspore.ops.triu
===================

.. py:function:: mindspore.ops.triu(input, diagonal=0)

    返回输入tensor的上三角形部分(包含对角线和上方的元素)，并将其他元素设置为0。

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **input** (Tensor) - 输入tensor，其rank至少为2。
        - **diagonal** (int，可选) - 指定对角线位置，默认 ``0`` 。

    返回：
        Tensor
