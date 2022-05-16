mindspore.ops.rnntloss
==================

.. py:function:: mindspore.ops.rnntloss(blank_label, acts, labels, input_lengths, label_lengths)

    基于网络的softmax输出计算其RNNTLoss和反向梯度。

    **参数：**

    - **blank_label** (int) - blank_label。仅支持常量值, 默认为0。
    - **acts** (Tensor) - 指定返回Tensor的列数。 Tensor的shape为 :math:`(B, T, U, V)`。数据类型必须是float16或float32
    - **labels** (Tensor) - 指定返回Tensor的数据类型。 Tensor的shape为 :math:`(B, U-1)`。数据类型必须是int32。
    - **input_lengths** (Tensor) - 指定返回Tensor的数据类型。Tensor的shape为 :math:`(B,)`。数据类型必须是int32。
    - **label_lengths** (Tensor) - 指定返回Tensor的数据类型。Tensor的shape为 :math:`(B,)`。数据类型必须是int32。

    **返回：**

    - **costs** (Tensor) - loss值。shape为 :math:`(B,)`的Tensor。 数据类型为int32。
    - **grads** (Tensor) - 反向梯度。返回值的shape和数据类型和 `acts`一致。

    **异常：**

    - **TypeError** - `acts`, `labels`, `input_lengths` 或 `label_lengths` 不是Tensor。
    - **TypeError** - `acts`的数据类型不是float16或float32。
    - **TypeError** - `labels`, `input_lengths` 或 `label_lengths`的数据类型不是int32。
