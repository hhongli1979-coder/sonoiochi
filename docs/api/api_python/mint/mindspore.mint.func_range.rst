mindspore.mint.range
====================

.. py:function:: mindspore.mint.range(start, end, step=1, *, dtype=None)

    返回一个长度为 :math:`\lfloor\frac{end - start}{step} + 1 \rfloor` 的一维Tensor，其元素从 `start` 开始，步长为 `step` ，且不超过 `end`。
    
    .. math::
        out_{i+1} = out_{i} + step

    参数：
        - **start** (number) - 序列中的第一个数字。
        - **end** (number) - 序列中的数值上限。
        - **step** (number，可选) - 表述序列中数值的步长。默认值 ``1``。
    
    关键字参数：
        - **dtype** (dtype，可选) - 输出Tensor的数据类型，默认 ``None``。当 `dtype` 为None时，如果 `start`、 `end`、 `step` 全为整数，则输出类型为int64；否则输出类型为float32。

    返回：
        一维Tensor。其类型由 `dtype` 决定。

    异常：
        - **RuntimeError** - `step` 为0。
        - **RuntimeError** - `start` 小于等于 `end`，且 `step` 小于0。
        - **RuntimeError** - `start` 大于等于 `end`，且 `step` 大于0。
