mindspore.mint.t
======================

.. py:function:: mindspore.mint.t(input)

    转置输入Tensor。

    参数：
        - **input** (Tensor) - 输入Tensor。

    返回：
        Tensor，转置2维Tensor，一维Tensor按原样返回。

    异常：
        - **ValueError** - 输入Tensor维度大于2。
        - **ValueError** - 输入空Tensor。
        - **TypeError** - 输入非Tensor。
