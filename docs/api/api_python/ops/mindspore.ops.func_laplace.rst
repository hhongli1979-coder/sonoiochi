mindspore.ops.laplace
======================

.. py:function:: mindspore.ops.laplace(shape, mean, lambda_param, seed=None)

    根据拉普拉斯分布生成随机数。

    其定义为：

    .. math::
        \text{f}(x;μ,λ) = \frac{1}{2λ}\exp(-\frac{|x-μ|}{λ}),

    其中 :math:`μ` 为均值，代表了 `mean`， :math:`λ` 为方差，代表了 `lambda_param`。

    .. warning::
        Ascend后端不支持随机数重现功能，因此 `seed` 参数不起作用。

    参数：
        - **shape** (tuple) - 指定生成随机Tensor的shape。格式为 :math:`(N,*)` ，其中 :math:`*` 表示任意数量的附加维度。
        - **mean** (Tensor) - 均值μ分布参数，用于指定峰值的位置。数据类型为float32。
        - **lambda_param** (Tensor) - 用于控制此随机分布方差的参数。拉普拉斯分布的方差等于 `lambda_param` 平方的两倍。数据类型为float32。
        - **seed** (int，可选) - 随机种子，用于生成随机数。默认值： ``None`` ，此时使用0作为seed。

    返回：
        Tensor。输出shape是由输入 `shape`、`mean` 和 `lambda_param` 经过广播后得到的shape。数据类型为float32。
