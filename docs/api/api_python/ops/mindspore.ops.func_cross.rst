mindspore.ops.cross
====================

.. py:function:: mindspore.ops.cross(input, other, dim=None)

    返回沿着维度 `dim` 上，`input` 和 `other` 的向量积（叉积）。

    参数：
        - **input** (Tensor) - 第一个输入tensor。
        - **other** (Tensor) - 第二个输入tensor。`other` 和 `input` 必须有相同的形状。
        - **dim** (int，可选) - 沿着此维进行叉积操作。指定的 `dim` 维上size必须为3。如果 `dim` 为 ``None`` ，则使用第一个大小为3的维度。默认 ``None`` 。

    返回：
        Tensor
