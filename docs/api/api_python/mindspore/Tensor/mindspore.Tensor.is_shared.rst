mindspore.Tensor.is_shared
==========================

.. py:method:: mindspore.Tensor.is_shared()

    判断当前Tensor是否位于共享内存。

    .. note::
        - 对于NPU Tensor，固定返回True。

    返回：
        Bool，如果该Tensor位于共享内存，则返回True，否则返回False。