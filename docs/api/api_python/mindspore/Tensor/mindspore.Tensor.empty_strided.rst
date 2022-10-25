mindspore.Tensor.empty_strided
===============================

.. py:method:: mindspore.Tensor.empty_strided(size, stride, dtype=mstype.float64, seed=None)

    使用指定的“大小”和“步幅”创建Tensor，并用未定义的数据填充。

    参数：
        - **size** (tuple[int]) - 输出Tensor的形状。
        - **stride** (tuple[int]) - 输出Tensor的步幅。
        - **dtype** (mindspore.dtype，可选) - 返回Tensor的所需数据类型。

    返回：
        具有指定大小和步幅并填充了未定义数据的Tensor。

    平台：
        ``Ascend`` ``GPU`` `` CPU``
