mindspore.mint.nn.LeakyReLU
============================

.. py:class:: mindspore.mint.nn.LeakyReLU(negative_slope=0.01, inplace=False)

    逐元素计算Leaky ReLU激活函数。

    该激活函数定义如下：

    .. math::
        \text{leaky_relu}(input) = \begin{cases}input, &\text{if } input \geq 0; \cr
        \text{negative_slope} * input, &\text{otherwise.}\end{cases}

    其中，:math:`negative\_slope` 表示 `negative_slope` 参数。

    更多细节详见 `Rectifier Nonlinearities Improve Neural Network Acoustic Models <https://ai.stanford.edu/~amaas/papers/relu_hybrid_icml2013_final.pdf>`_ 。

    LeakyReLU函数图：

    .. image:: ../images/LeakyReLU.png
        :align: center
    
    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **negative_slope** (Union[int, float], 可选) - `input` 小于0时激活函数的斜率，默认值： ``0.01`` 。
        - **inplace** (bool, 可选) - 控制是否原地更新计算, 默认值： ``False`` 。

    输入：
        - **input** （Tensor） - 计算LeakyReLU的任意维度的Tensor。

    输出：
        Tensor，数据类型和shape与 `input` 相同。

    异常：
        - **TypeError** - `input` 不是Tensor。
        - **TypeError** - `negative_slope` 不是浮点数或整数。
