mindspore.mint.clamp
====================

.. py:function:: mindspore.mint.clamp(input, min=None, max=None) -> Tensor

    将输入tensor的所有元素限制在范围 [min, max] 内。

    .. math::
        out_i= \left\{
        \begin{array}{align}
            max & \text{ if } input_i\ge max \\
            input_i & \text{ if } min \lt input_i \lt max \\
            min & \text{ if } input_i \le min \\
        \end{array}\right.

    .. note::
        - `min` 和 `max` 不能同时为None；
        - 当 `min` 为None，`max` 不为None时，Tensor中大于 `max` 的元素会变为 `max`；
        - 当 `min` 不为None，`max` 为None时，Tensor中小于 `min` 的元素会变为 `min`；
        - 当 `min` 大于 `max` 时，Tensor中所有元素的值会被置为 `max`；
        - `input`，`min` 和 `max` 的数据类型需支持隐式类型转换，且不能为bool类型。

    参数：
        - **input** (Tensor) - 输入tensor。
        - **min** (Union(Tensor, float, int)，可选) - 指定最小值。默认 ``None`` 。
        - **max** (Union(Tensor, float, int)，可选) - 指定最大值。默认 ``None`` 。

    返回：
        Tensor

