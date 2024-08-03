mindspore.mint.nn.Mish
=======================

.. py:class:: mindspore.mint.nn.Mish

    逐元素计算输入Tensor的MISH（Self Regularized Non-Monotonic Neural Activation Function 自正则化非单调神经激活函数）。

    详情请查看 :func:`mindspore.mint.nn.functional.mish` 。

    输入：
        - **input** (Tensor) - 输入Tensor。
          支持数据类型：

          - GPU/CPU：float16、float32、float64。
          - Ascend：float16、float32、bfloat16。

    输出：
        Tensor，与 `input` 的shape和数据类型相同。
