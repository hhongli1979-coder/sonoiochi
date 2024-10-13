mindspore.Tensor.clone
======================

.. py:method:: mindspore.Tensor.clone()

    复制 `self` ，并返回一个新的Tensor。

    .. note::
        该函数是可微分的，梯度将直接从该函数的计算结果流向 `self` 。

    返回：
        复制的Tensor。
