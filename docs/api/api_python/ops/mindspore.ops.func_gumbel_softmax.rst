mindspore.ops.gumbel_softmax
============================

.. py:function:: mindspore.ops.gumbel_softmax(logits, tau=1.0, hard=False, dim=-1)

    返回从Gumbel-Softmax分布中采样的结果，并可选择进行离散化。

    参数：
        - **logits** (Tensor) - 未归一化的对数概率。
        - **tau** (float，可选) - 非负标量温度。默认 ``1.0`` 。
        - **hard** (bool，可选) - 为 ``True`` 时返回one-hot离散型tensor；否则，返回在 `dim` 维度上进行softmax运算后的tensor。可反向求导。默认 ``False`` 。
        - **dim** (int，可选) - 计算softmax的维度。默认 ``-1`` 。

    返回：
        Tensor
