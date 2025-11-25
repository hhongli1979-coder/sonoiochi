mindspore.mint.mean
===================

.. py:function:: mindspore.mint.mean(input, *, dtype=None) -> Tensor

    计算tensor的均值。

    参数：
        - **input** (Tensor[Number]) - 输入tensor。

    关键字参数：
        - **dtype** (:class:`mindspore.dtype`, 可选) - 返回的数据类型。默认 ``None`` 。

    返回：
        Tensor。


    .. py:function:: mindspore.mint.mean(input, dim, keepdim=False, *, dtype=None) -> Tensor
        :noindex:

    默认情况下，移除输入所有维度，返回 `input` 中所有元素的平均值。也可仅缩小指定维度 `dim` 大小至1。 `keepdim` 控制输出和输入的维度是否相同。

    .. note::
        Tensor类型的 `dim` 仅用作兼容旧版本，不推荐使用。

    参数：
        - **input** (Tensor[Number]) - 输入tensor。
        - **dim** (Union[int, tuple(int), list(int), Tensor]) - 要减少的维度。只允许常量值。假设 `input` 的秩为r，取值范围[-r,r)。
        - **keepdim** (bool) - 如果为 ``True`` ，则保留缩小的维度，大小为1。否则移除维度。默认值： ``False`` 。

    关键字参数：
        - **dtype** (:class:`mindspore.dtype`, 可选) - 返回的数据类型。默认 ``None`` 。

    返回：
        Tensor。
