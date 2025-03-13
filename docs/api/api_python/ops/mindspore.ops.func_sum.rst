mindspore.ops.sum
==================

.. py:function:: mindspore.ops.sum(input, dim=None, keepdim=False, *, dtype=None)

    计算tensor在指定维度上元素的和。

    .. note::
        Tensor类型的 `dim` 仅用作兼容旧版本，不推荐使用。

    参数：
        - **input** (Tensor) - 输入tensor。
        - **dim** (Union[None, int, tuple(int), list(int), Tensor]) - 求和的维度。如果 `dim` 为 ``None`` ，对tensor中的所有元素求和； 如果 `dim` 为tuple, list或Tensor，将对 `dim` 中所有维度求和，取值范围必须在 :math:`[-input.ndim, input.ndim)` 。默认 ``None`` 。
        - **keepdim** (bool) - 是否保留输出tensor的维度，如果为 ``True`` ，保持对应的维度且长度为1。如果为 ``False`` ，不保持维度。默认 ``False`` 。

    关键字参数：
        - **dtype** (:class:`mindspore.dtype`, 可选) - 期望输出tensor的类型。默认 ``None`` 。

    返回：
        Tensor
