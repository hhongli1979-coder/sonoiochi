mindspore.ops.leaky_relu
========================

.. py:function:: mindspore.ops.leaky_relu(input, alpha=0.2)

    逐元素计算输入的leaky_relu激活函数值。

    该激活函数定义如下：

    .. math::
        \text{leaky_relu}(input) = \begin{cases}input, &\text{if } input \geq 0; \cr
        {\alpha} * input, &\text{otherwise.}\end{cases}

    其中，:math:`\alpha` 表示 `alpha` 参数。

    更多细节详见 `Rectifier Nonlinearities Improve Neural Network Acoustic Models <https://ai.stanford.edu/~amaas/papers/relu_hybrid_icml2013_final.pdf>`_ 。

    LeakyReLU函数图：

    .. image:: ../images/LeakyReLU.png
        :align: center

    参数：
        - **input** (Tensor) - 输入tensor。
        - **alpha** (Union[int, float]，可选) - `input` 的元素小于0时激活函数的斜率，默认 ``0.2`` 。

    返回：
        Tensor
