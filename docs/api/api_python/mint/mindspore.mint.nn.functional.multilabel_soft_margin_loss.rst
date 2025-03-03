mindspore.mint.nn.functional.multilabel_soft_margin_loss
=========================================================
.. py:function:: mindspore.mint.nn.functional.multilabel_soft_margin_loss(input, target, weight=None, reduction='mean')
    
    计算预测值和标签值之间的多标签分类损失。
    
    更多参考详见 :class:`mindspore.mint.nn.MultiLabelSoftMarginLoss`。
    
    参数：
        - **input** (Tensor) - 任意维度的Tensor。数据类型为float16或float32。
        - **target** (Tensor) - 输入标签，任意维度的Tensor。数据类型为float16或float32。
        - **weight** (Tensor，可选) - 每个标签的权重，任意维度的Tensor。数据类型为float16或float32。默认值： ``None`` 。
        - **reduction** (str，可选) - 指定应用于输出结果的规约计算方式，可选 ``'none'`` 、 ``'mean'`` 、 ``'sum'`` ，默认值： ``'mean'`` 。
          - ``'none'``：不应用规约方法。
          - ``'mean'``：计算输出元素的平均值。
          - ``'sum'``：计算输出元素的总和。
    
    返回：
        - Tensor。如果 `reduction` 为 ``'mean'`` 或 ``'sum'`` 时，shape为 `Tensor Scalar` 。
        - 如果 `reduction` 为 ``'none'`` ，输出的shape则是 `input` 和 `target` 广播之后的shape。
    
    异常：
        - **ValueError** - 如果 `reduction` 不为 ``'mean'``， ``'sum'`` 或 ``''none'`` 中的一个。
        - **ValueError** - 如果 `input` 和 `target` 无法广播。
        - **TypeError** - 如果 `input` 和 `target` 数据类型不一致。
