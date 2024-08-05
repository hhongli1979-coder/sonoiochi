mindspore.mint.nn.BatchNorm1d
=========================

.. py:class:: mindspore.mint.nn.BatchNorm1d(num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True, dtype=None)

    在二维或三维输入（mini-batch 一维输入或二维输入）上应用批归一化（Batch Normalization Layer），避免内部协变量偏移。
    归一化在卷积网络中被广泛的应用。请见论文 `Batch Normalization: Accelerating Deep Network Training by 
    Reducing Internal Covariate Shift <https://arxiv.org/abs/1502.03167>`_ 。

    使用mini-batch数据和学习参数进行训练，计算公式如下。

    .. math::
        y = \frac{x - \mathrm{E}[x]}{\sqrt{\mathrm{Var}[x] + \epsilon}} * \gamma + \beta

    参数：
        - **num_features** (int) - 特征数量或输入 `x` 中的通道数量 `C` 。
        - **eps** (float) - :math:`\epsilon` 加在分母上的值，以确保数值稳定。默认值： ``1e-5`` 。
        - **momentum** (float) - 动态均值和动态方差所使用的动量。默认值： ``0.1`` 。
        - **affine** (bool) - bool类型。设置为 ``True`` 时，可学习到 :math:`\gamma` 和 :math:`\beta` 值。默认值： ``True`` 。
        - **track_running_stats** (bool) - bool类型。设置为 ``True`` 时，会跟踪运行时的均值和方差。
        - **dtype** (:class:`mindspore.dtype`) - Parameters的dtype。默认值： ``None`` 。

    输入：
        - **x** (Tensor) - 输入shape为 :math:`(N, C)` 或 :math:`(N, C, L)` 的Tensor，其中 `N` 为batch， `C` 为特征数量或通道数量， `L` 为序列长度。支持数据类型：float16、float32。

    输出：
        Tensor，归一化后的Tensor，shape为 :math:`(N, C)` 或 :math:`(N, C, L)` 。

    异常：
        - **TypeError** - `num_features` 不是整数。
        - **TypeError** - `eps` 不是浮点数。
        - **ValueError** - `num_features` 小于1。
        - **ValueError** - `momentum` 不在范围[0, 1]内。
