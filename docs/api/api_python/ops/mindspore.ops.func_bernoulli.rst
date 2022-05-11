mindspore.ops.Bernoulli
======================

.. py:class:: mindspore.ops.Bernoulli(x, p=None, seed=-1)

    随机将输出的元素设置为0或1，服从伯努利分布。

    .. math::

        out_{i} ~ Bernoulli(p = x_{i}) if p is None else Bernoulli(p = p_{i})

    **参数：**

    - **x** (Tensor) - 任意维度的Tensor，其数据类型为int8, uint8, int16, int32，int64，bool, float32或float64。当p为None时，`x` 中每个值代表输出Tensor中对应位置为1的概率。
    - **p** (Tensor) - 任意维度的Tensor，shape与x保持一致。其数据类型为float32或float64。当 `p` 不为None时, `p` 中每个值代表输出Tensor中对应位置为1的概率。默认值：None。
    - **seed** (int) - 随机种子，用于生成随机数，数值范围是正数，默认取当前时间。默认值：-1。

    **输出：**

    - **output** (Tensor) - shape和数据类型与 `x` 相同。

    **异常：**

    - **TypeError** - `x` 的数据类型不在int8, uint8, int16, int32，int64，bool, float32和float64中。
    - **TypeError** - `p` 的数据类型既不是float16也不是float32。
    - **TypeError** - `seed` 不是int。