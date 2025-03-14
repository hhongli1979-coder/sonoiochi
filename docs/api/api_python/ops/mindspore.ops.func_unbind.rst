mindspore.ops.unbind
========================

.. py:function:: mindspore.ops.unbind(input, dim=0)

    将输入tensor按照指定的维度分解成多个子tensor。

    参数：
        - **input** (Tensor) - 输入tensor，其rank必须大于0。
        - **dim** (int) - 指定分解的维度。默认 ``0`` 。

    返回：
        一个由tensor组成的Tuple。
