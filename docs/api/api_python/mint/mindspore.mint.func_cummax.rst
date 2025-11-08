mindspore.mint.cummax
======================

.. py:function:: mindspore.mint.cummax(input, dim)

    返回一个元组（最值、索引），其中最值是输入tensor `input` 沿维度 `dim` 的累积最大值，索引是每个最大值的索引位置。

    .. math::
        \begin{array}{ll} \\
            y_{i} = \max(x_{1}, x_{2}, ... , x_{i})
        \end{array}

    .. note::
        Ascend不支持GE后端。

    参数：
        - **input** (Tensor) - 输入tensor，要求维度大于0。
        - **dim** (int) - 算子操作的维度，维度的大小范围是[-input.ndim, input.ndim - 1]。

    返回：
        输出tensors，包含累积最大值和对应索引。每个输出tensor的形状和输入tensor的形状相同。

    异常：
        - **ValueError** - `dim` 不在范围[-input.ndim, input.ndim - 1]内。
