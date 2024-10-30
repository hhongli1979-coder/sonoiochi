mindspore.ops.function.array_func.expand_as
===========================================

.. py:function:: mindspore.ops.function.array_func.expand_as(input, other)

    将目标张量的维度通过广播扩展为输入张量的维度。

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **input** (Tensor) - 输入Tensor，被扩展的张量。
        - **other** (Tensor) - 目标tensor，即扩展到other的shape。

    返回：
        维度与目标张量相同的Tensor。输出张量的维度必须遵守广播规则。广播规则指输出张量的维度需要扩展为输入张量的维度，如果目标张量的维度大于输入张量的维度，则不满足广播规则。

    异常：
        - **TypeError** - 如果 `input` 不是Tensor。
        - **TypeError** - 如果 `other` 不是Tensor。
