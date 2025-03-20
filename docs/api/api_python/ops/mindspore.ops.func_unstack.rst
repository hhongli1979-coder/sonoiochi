mindspore.ops.unstack
=======================

.. py:function:: mindspore.ops.unstack(input_x, axis=0)

    根据指定轴对输入tensor进行分解。

    参数：
        - **input_x** (Tensor) - 输入tensor。rank必须大于0。
        - **axis** (int) - 指定矩阵分解的轴。默认 ``0`` 。

    返回：
        Tensor组成的tuple。每个tensor对象的shape相同。