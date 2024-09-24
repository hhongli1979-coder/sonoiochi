mindspore.ops.TypeAs
===================

.. py:class:: mindspore.ops.Cast

    转换输入Tensor的数据类型。

    .. note::
        将复数转换为bool类型的时候，不考虑复数的虚部，只要实部不为零， 返回True， 否则返回False。

    输入：
        - **input** (Tensor) - 输入要进行数据类型转换的Tensor，其shape为 :math:`(x_0, x_1, ..., x_R)` 。
        - **other** (Tensor) - 数据类型为指定类型的Tensor，其shape为 :math:`(x_0, x_1, ..., x_R)` 。

    输出：
        Tensor，其shape与 `input` 相同，即 :math:`(x_1, x_2, ..., x_R)` 。

    异常：
        - **TypeError** - `input` 不是Tensor。
        - **TypeError** - `other` 不是Tensor。