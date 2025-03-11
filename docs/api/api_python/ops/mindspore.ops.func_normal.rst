mindspore.ops.normal
======================

.. py:function:: mindspore.ops.normal(shape, mean, stddev, seed=None)

    返回符合正态（高斯）分布的随机tensor。

    .. warning::
        Ascend后端不支持随机数重现功能， `seed` 参数不起作用。

    参数：
        - **shape** (tuple) - Tuple: :math:`(N,*)` ，其中 :math:`*` 表示任何数量的附加维度。
        - **mean** (Union[Tensor, int, float]) - 均值μ，指定分布的峰值。
        - **stddev** (Union[Tensor, int, float]) - 标准差σ。大于0。
        - **seed** (int，可选) - 随机种子。取值须为非负数。默认 ``None`` ，等同于 ``0`` 。

    返回：
        Tensor
