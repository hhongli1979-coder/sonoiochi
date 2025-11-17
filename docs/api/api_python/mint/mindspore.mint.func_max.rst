mindspore.mint.max
===================

.. py:function:: mindspore.mint.max(input) -> Tensor

    返回输入tensor的最大值。

    参数：
        - **input** (Tensor) - 输入的tensor。

    返回：
        Tensor，值为输入tensor的最大值，数据类型与 `input` 相同。

    .. py:function:: mindspore.mint.max(input, dim, keepdim=False)
        :noindex:

    在给定维度上计算输入tensor的最大值，并返回最大值及其索引。

    参数：
        - **input** (Tensor) - 输入任意维度的tensor，输入的shape为 :math:`(input_1, input_2, ..., input_N)` ，不支持复数tensor。
        - **dim** (int) - 指定计算维度。
        - **keepdim** (bool, 可选) - 输出tensor是否保留维度。默认 ``False``。

    返回：
        输出tensors，两个tensor组成tuple(values, index)，包含输入tensor沿指定维度 `dim` 的最大值及其索引。

        - **values** (Tensor) - 输入tensor沿给定维度的最大值，数据类型和 `input` 相同，shape和 `index` 相同。
        - **index** (Tensor) - 输入tensor沿给定维度的最大值索引，数据类型为 `mindspore.int64` 。如果 `keepdim` 为 ``True`` ，输出tensor的维度是 :math:`(input_1, input_2, ...,input_{dim-1}, 1, input_{dim+1}, ..., input_N)` 。否则输出维度为 :math:`(input_1, input_2, ...,input_{dim-1}, input_{dim+1}, ..., input_N)` 。

    

    .. py:function:: mindspore.mint.max(input, other) -> Tensor
        :noindex:

    详情请参考 :func:`mindspore.mint.maximum`。
