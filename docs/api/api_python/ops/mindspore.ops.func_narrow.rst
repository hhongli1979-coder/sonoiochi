mindspore.ops.narrow
=====================

.. py:function:: mindspore.ops.narrow(input, axis, start, length)

    返回输入tensor的缩小版本，缩小方式为沿着指定轴 'axis' ，从 'start' 位置开始截取，截取长度为 'length' 。

    参数：
        - **input** (Tensor) - 输入tensor。
        - **axis** (int) - 指定的轴。
        - **start** (int) - 指定起始位置。
        - **length** (int) - 指定长度。

    返回：
        Tensor

