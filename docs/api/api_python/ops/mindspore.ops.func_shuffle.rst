mindspore.ops.shuffle
=====================

.. py:function:: mindspore.ops.shuffle(x, seed=None)

    沿着第一维随机打乱tensor。

    参数：
        - **x** (Tensor) - 输入tensor。
        - **seed** (int, 可选) - 随机数种子，必须为非负数，默认 ``None`` 。如果 `seed` 为None或0，则替换为随机生成的值。

    返回：
        Tensor
