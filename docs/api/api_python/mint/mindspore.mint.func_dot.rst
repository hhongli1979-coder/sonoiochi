mindspore.mint.dot
====================

.. py:function:: mindspore.mint.dot(input, other)

    计算两个1DTensor的点积。

    参数：
        - **input** (Tensor) - 点积的第一个输入tensor，须为一维。
        - **other** (Tensor) - 点积的第二个输入tensor，须为一维。

    返回：
        Tensor，shape为[], 类型与input一致。

    异常：
        - **RuntimeError** - `input` 和 `other` 的数据类型不一致。
        - **RuntimeError** - `input` 和 `other` 的shape不一致。
        - **RuntimeError** - `input` 或 `other` 不是一维。