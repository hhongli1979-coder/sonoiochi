mindspore.numpy.argmax
======================

.. py:function:: mindspore.numpy.argmax(a, axis=None)

    返回沿某个轴最大值的索引。

    .. note::
        不支持numpy参数 `out` 。 在Ascend上，如果存在多个最大值的情况，返回的索引可能不一定对应于第一次出现的值。

    参数：
        - **a** (Union[int, float, bool, list, tuple, Tensor]) - 输入的数组。
        - **axis** (int, 可选) - 默认情况下

    返回：
        Tensor，原数组中最大值的索引的数组。 具有和输入参数a的指定轴的维度相同的shape