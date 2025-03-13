mindspore.ops.cosine_embedding_loss
===================================

.. py:function:: mindspore.ops.cosine_embedding_loss(input1, input2, target, margin=0.0, reduction="mean")

    余弦相似度损失函数，用于测量两个tensor之间的相似性。

    给定两个tensor :math:`input1` 和 :math:`input2` ，以及一个tensor标签 :math:`target` ，值为1或-1，公式如下：

    .. math::
        loss(input1, input2, target) = \begin{cases}
        1-cos(input1, input2), & \text{if } target = 1\\
        max(0, cos(input1, input2)-margin), & \text{if } target = -1\\
        \end{cases}

    参数：
        - **input1** (Tensor) - 输入tensor。
        - **input2** (Tensor) - 输入tensor。
        - **target** (Tensor) - 输入值为1或-1。
        - **margin** (float，可选) - 指定运算的调节因子，取值范围[-1.0, 1.0]。默认 ``0.0`` 。
        - **reduction** (str，可选) - 指定应用于输出结果的规约计算方式，默认 ``'mean'`` 。

          - ``"none"``：不应用规约方法。
          - ``"mean"``：计算输出元素的平均值。
          - ``"sum"``：计算输出元素的总和。

    返回：
        Tensor或Scalar。
