mindspore.ops.renorm
====================

.. py:function:: mindspore.ops.renorm(input, p, axis, maxnorm)

    对tensor沿着指定轴进行重新规范化。
    当子tensor的 `p` 范数大于 `maxnorm` 时，子tensor需要将相应位置的原始值除以子tensor的 `p` 范数，然后再乘以 `maxnorm` 。否则其值不需要改变。

    参数：
        - **input** (Tensor) - 输入张量，类型为float32或者float16。
        - **p** (int) - 范数计算的幂。
        - **axis** (int) - 获得子张量的维度。
        - **maxnorm** (float32) - 给定的最大范数。

    返回：
        Tensor

    异常：
        - **TypeError** - `maxnorm` 不是float32类型。
        - **ValueError** - `p` 小于1。
