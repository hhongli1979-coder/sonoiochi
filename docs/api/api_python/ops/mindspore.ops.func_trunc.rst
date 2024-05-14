mindspore.ops.trunc
===================

.. py:function:: mindspore.ops.trunc(input)

    返回一个新的Tensor，该Tensor具有输入元素的截断整数值。

    参数：
        - **input** (Tensor) - 任意维度的Tensor。支持的数据类型:

          - Ascend: float16、float32、bfloat16。
          - GPU/CPU: float16、float32、float64、int8、int32、uint8。

    返回：
        Tensor，shape和数据类型与 `input` 相同。

    异常：
        - **TypeError** - `input` 不是Tensor。
        - **TypeError** - 如果 `input` 的数据类型不在支持的类型列表中。
