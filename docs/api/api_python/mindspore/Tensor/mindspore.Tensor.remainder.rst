mindspore.Tensor.remainder
===========================

.. py:method:: mindspore.Tensor.remainder(divisor)

    逐元素计算 `self` 除以 `divisor` 后的余数。结果与除数同号且绝对值小于除数的绝对值。

    支持广播和隐式数据类型提升。

    .. math::
        self.remainder(divisor) = self - self.div(divisor, rounding\_mode="floor") * divisor

    参数：
        - **divisor** (Union[Tensor, numbers.Number, bool]) - 被除数为数值型、bool或数据类型为数值型或bool的Tensor。

    返回：
        Tensor，经过隐式类型提升和广播。

    异常：
        - **TypeError** - 如果 `self` 和 `divisor` 不是以下类型之一：(tensor, tensor)，(tensor, number)或(tensor, bool)。
        - **ValueError** - 如果 `self` 和 `divisor` 不能被广播。
