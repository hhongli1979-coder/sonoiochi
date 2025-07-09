mindspore.mint.remainder
========================

.. py:function:: mindspore.mint.remainder(input, other) -> Tensor

    逐元素计算 `input` 除以 `other` 后的余数。结果与除数同号且绝对值小于除数的绝对值。

    支持广播和隐式数据类型提升。

    该运算可通过 :func:`mindspore.mint.div`来实现：

    .. code:: python

        remainder(input, other) == input - input.div(other, rounding_mode="floor") * other

    .. note::
        输入不支持复数类型。至少一个输入为tensor，且不能都为布尔型tensor。

    参数：
        - **input** (Union[Tensor, numbers.Number, bool]) - 被除数
        - **other** (Union[Tensor, numbers.Number, bool]) - 除数

    返回：
        Tensor

