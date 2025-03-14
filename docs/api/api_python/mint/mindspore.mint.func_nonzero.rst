mindspore.mint.nonzero
======================

.. py:function:: mindspore.mint.nonzero(input, *, as_tuple=False)

    返回所有非零元素下标位置。

    参数：
        - **input** (Tensor) - 输入tensor。

          - Ascend: 其秩可以等于0，O2模式除外。
          - CPU/GPU: 其秩应大于等于1。

    关键字参数：
        - **as_tuple** (bool, 可选) - 是否以tuple形式输出。默认 ``False`` 。

    返回：
        - 当as_tuple=False，返回tensor。
        - 当as_tuple=True，返回由tensor组成的tuple。

    异常：
        - **RuntimeError** - 在CPU或者GPU或者Ascend的O2模式中，如果 `input` 的维度为0。