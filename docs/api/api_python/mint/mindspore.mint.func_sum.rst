mindspore.mint.sum
==================
.. py:function:: mindspore.mint.sum(input, *, dtype=None) -> Tensor

    计算tensor所有元素的和。

    参数：
        - **input** (Tensor) - 输入tensor。

    关键字参数：
        - **dtype** (:class:`mindspore.dtype`, 可选) - 期望输出tensor的类型。默认 ``None`` 。

    返回：
        Tensor， `input` 所有元素的和。

    .. py:function:: mindspore.mint.sum(input, dim, keepdim=False, *, dtype=None) -> Tensor
        :noindex:

    计算tensor指定维度元素的和。

    .. note::
        Tensor类型的 `dim` 仅用作兼容旧版本，不推荐使用。

    参数：
        - **input** (Tensor) - 输入tensor。
        - **dim** (Union[int, tuple(int), list(int), Tensor]) - 求和的维度。
          如果 `dim` 为int组成的tuple或list，将对tuple中的所有维度求和，取值范围必须在 :math:`[-input.ndim, input.ndim)` 。
        - **keepdim** (bool) - 输出tensor是否保留维度。默认 ``False`` 。

    关键字参数：
        - **dtype** (:class:`mindspore.dtype`, 可选) - 期望输出tensor的类型。默认 ``None`` 。

    返回：
        Tensor， `input` 指定维度的和。

    异常：
        - **ValueError** - `dim` 取值不在 :math:`[-input.ndim, input.ndim)` 范围。
