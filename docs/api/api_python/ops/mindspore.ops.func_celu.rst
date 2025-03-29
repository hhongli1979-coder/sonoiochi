mindspore.ops.celu
========================

.. py:function:: mindspore.ops.celu(x, alpha=1.0)

    逐元素计算输入的celu激活函数值。

    该激活函数定义如下：

    .. math::
        \text{CeLU}(x) = \max(0,x) + \min(0, \alpha * (\exp(x/\alpha) - 1))
    
    详情请参考： `celu <https://arxiv.org/abs/1704.07483>`_ 。

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    CELU函数图：

    .. image:: ../images/CELU.png
        :align: center

    参数：
        - **x** (Tensor) - 输入tensor。
        - **alpha** (float，可选) - celu公式定义的阈值 :math:`\alpha` 。默认 ``1.0`` 。

    返回：
        Tensor
