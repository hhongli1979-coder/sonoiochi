mindspore.nn.utils.rnn.pad_sequence
===================================

.. py:function:: mindspore.nn.utils.rnn.pad_sequence(sequences, batch_first=False, padding_value=0.0, padding_side="right")

    使用 `padding_value` 填充需要改变长度的张量列表。

    `pad_sequence` 沿着新维度堆叠张量列表，并将它们填充到相同长度。
    `sequences` 可以是大小为 `L x *` 的序列列表，其中 `L` 是序列的长度，`*` 是任意数量的维度（包括 0）。
    如果 `batch_first` 为 ``True``，则输出的大小为 `B x T x *`，否则为 `T x B x *`，其中 `B` 是批大小（ `sequences` 中的元素数量），`T` 是最长序列的长度。

    参数：
        - **sequences** (list[Tensor]) - 需要变换长度的Tensor列表。
        - **batch_first** (bool，可选) - 如果为 ``True`` ，输出格式为 `B x T x *`，如果为 ``False``， 输出格式为 `T x B x *`。默认值： ``False`` 。
        - **padding_value** (float，可选) - 填充元素值。默认值： ``0.0`` 。
        - **padding_side** (str，可选) - 填充方向（左或右）。默认值： ``"right"`` 。

    返回：
        Tensor。Tensor的dtype与 `sequences` 一致。

    异常：
        - **TypeError** - `sequences` 中Tensor的dytpe不一致。
        - **ValueError** - `sequences` 不都是Tensor。
        - **ValueError** - `padding_side` 的值不为 ``"right"`` 或 ``"left"``。
        - **ValueError** - `sequences` 中Tensor的维度未按照 `L x *` 定义。
