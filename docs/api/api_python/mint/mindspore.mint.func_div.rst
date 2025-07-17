mindspore.mint.div
=====================

.. py:function:: mindspore.mint.div(input, other, *, rounding_mode=None) -> Tensor

    逐元素计算 `input` 除以 `other` 的商。

    .. math::
        out_{i} = input_{i} / other_{i}

    .. note::
        - 当两个输入具有不同的shape时，它们的shape必须要能广播为一个共同的shape。
        - 两个输入不能同时为bool类型。[True, Tensor(True), Tensor(np.array([True]))]等都为bool类型。
        - 两个输入支持隐式类型转换。

    参数：
        - **input** (Union[Tensor, Number, bool]) - 被除数。
        - **other** (Union[Tensor, Number, bool]) - 除数。

    关键字参数：
        - **rounding_mode** (str, 可选) - 应用于计算结果的舍入类型。默认 ``None`` 。三种类型被定义为:

          - **None**：相当于Python中的 `true division` 或NumPy中的 `true_divide` 。
          - **"floor"**：向下取整。相当于Python中的 `floor division` 或NumPy中的 `floor_divide` 。
          - **"trunc"**：向0取整。相当于C语言风格的整数除法。

    返回：
        Tensor
