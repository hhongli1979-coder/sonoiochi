mindspore.Tensor.stride
=======================

.. py:method:: mindspore.Tensor.stride(dim=None)

    返回Tensor的步长。

    如果 `dim` 是None，返回包含所有步长的tuple。

    如果 `dim` 不是None，返回所在维度的步长。

    参数：
        - **dim** (int) - 返回哪个维度的步长。默认值：None。

    返回：
        Tensor的步长（tuple或者int）。


    异常：
        - **ValueError** - `dim` 不在 :math:`[-tensor.dim, tensor.dim)` 区间内。
