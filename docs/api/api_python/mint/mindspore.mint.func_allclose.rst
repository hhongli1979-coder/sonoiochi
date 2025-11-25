mindspore.mint.allclose
=======================

.. py:function:: mindspore.mint.allclose(input, other, rtol=1e-05, atol=1e-08, equal_nan=False)

    返回一个布尔型标量，表示 `input` 的每个元素均与 `other` 的对应元素在给定容忍度内“接近”。其中“接近”的数学公式为：

    .. math::
        |input-other| ≤ atol + rtol × |other|

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **input** (Tensor) - 对比的第一个输入tensor，支持的类型有mindspore.float16、mindspore.float32、mindspore.float64、mindspore.int8、mindspore.int16、mindspore.int32、mindspore.int64、mindspore.uint8，Ascend平台额外支持mindspore.bfloat16和bool类型。
        - **other** (Tensor) - 对比的第二个输入tensor，数据类型必须与 `input` 相同。
        - **rtol** (Union[float, int, bool], 可选) - 相对容忍度。默认 ``1e-05``。
        - **atol** (Union[float, int, bool], 可选) - 绝对容忍度。默认 ``1e-08``。
        - **equal_nan** (bool, 可选) - 若为 ``True`` ，则两个NaN被视为相同。默认 ``False`` 。

    返回：
        布尔型标量。

    异常：
        - **ValueError** - `input` 和 `other` 无法广播。
