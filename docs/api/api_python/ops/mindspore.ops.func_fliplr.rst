mindspore.ops.fliplr
=====================

.. py:function:: mindspore.ops.fliplr(input)

    将输入Tensor中每一行的元素沿水平方向进行翻转，同时保持矩阵的列数不变。

    参数：
        - **input** (Tensor) - 输入Tensor。

    返回：
        每一行元素翻转后的Tensor。

    异常：
        - **TypeError** - `input` 不是Tensor。
