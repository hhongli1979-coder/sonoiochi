mindspore.mint.nansum
=====================

.. py:function:: mindspore.mint.nansum(input, dim=None, keepdim=False, *, dtype=None) -> Tensor

    计算 `input` 指定维度元素的和，将非数值(NaNs)处理为零。

    .. warning::
        - 仅支持 Atlas A2 训练系列产品。
        - 这是一个实验性API，后续可能修改或删除。

    参数：
        - **input** (Tensor) - 输入tensor。
        - **dim** (Union[int, tuple(int)], 可选) - 求和的维度。取值范围[-rank(`input`), rank(`input`))。默认值： ``None`` ，对tensor中的所有元素求和。
        - **keepdim** (bool, 可选) - 输出tensor是否保持维度。默认值： ``False`` ，不保留维度。

    关键字参数：
        - **dtype** (:class:`mindspore.dtype`, 可选) - 输出tensor的类型。默认值： ``None`` 。

    返回：
        Tensor
