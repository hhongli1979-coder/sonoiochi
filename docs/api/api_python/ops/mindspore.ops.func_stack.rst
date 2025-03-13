mindspore.ops.stack
====================

.. py:function:: mindspore.ops.stack(tensors, axis=0)

    在指定轴上对输入的tensors进行堆叠。

    参数：
        - **tensors** (Union[tuple, list]) - 输入多个tensor对象组成的tuple或list，每个tensor具有相同shape和数据类型。
        - **axis** (int) - 指定堆叠运算的轴。取值范围为[-(R+1), R+1), R为输入tensor的秩。默认 ``0`` 。

    返回：
        Tensor