mindspore.ops.add_layer_norm
============================

.. py:function:: mindspore.ops.add_layer_norm(x1, x2, gamma, beta, eps=1e-5, additionalOut=False)

    实现AddLayerNorm功能。

    公式如下，
    .. math::
        x = x1 + x2
    .. math::
        y = \frac{x - \mathrm{E}[x]}{\sqrt{\mathrm{Var}[x] + \epsilon}} * \gamma + \beta

    其中， :math:`\gamma` 为 `weight`， :math:`\beta` 为 `bias`， :math:`\epsilon` 为 `eps`。

    参数：
        - **x1** (Tensor) - 表示AddLayerNorm中加法计算的输入，将会在算子内做 x1 + x2 的计算并对计算结果做层归一化。
        - **x2** (Tensor) - 表示AddLayerNorm中加法计算的输入，将会在算子内做 x1 + x2 + bias 的计算并对计算结果做层归一化。
        - **gamma** (Tensor) - 对应LayerNorm计算公式中的 gamma，表示层归一化中的 gamma 参数。shape支持 1 维度，数据维度和x1/x2的尾轴相同
        - **beta** (Tensor) - 对应LayerNorm计算公式中的 beta ，表示层归一化中的 beta 参数。shape支持 1 维度，数据维度和x1/x2的尾轴相同
        - **eps** (float, 可选) - 添加到分母中的值，以确保数值稳定。默认值： ``1e-5`` 。
        - **additionalOut** (bool, 可选) - 表示是否开启x=x1+x2的输出, 默认值： ``False`` 。

    返回：
        tuple[Tensor]，3个Tensor组成的tuple，层归一化输入和更新后的参数。

        - **y** (Tensor) - 层归一化输入，数据类型和shape与 `x1` 相同。
        - **mean** (Tensor) - 输入的均值。
        - **rstd** (Tensor) - 输入的标准差的倒数，shape同 `mean` 一致。
        - **x** (Tensor) - `x1` + `x2` 的输出。

    异常：
        - **TypeError** - `x1` 不是Tensor。
        - **TypeError** - `x2` 不是Tensor。
        - **TypeError** - `gamma` 不是Tensor。
        - **TypeError** - `beta` 不是Tensor。
        - **TypeError** - `eps` 不是float。
        - **TypeError** - `additionalOut` 不是bool。