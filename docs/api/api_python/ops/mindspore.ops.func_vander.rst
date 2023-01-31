mindspore.ops.vander
====================

.. py:function:: mindspore.ops.vander(x, N=None, increasing=False)

    使使用输入的1-D Tensor来生成Vandermend矩阵。

    输出矩阵的列是输入Tensor的幂。幂的顺序由布尔参数 `increasing` 决定。

    参数：
        - **x** (Tensor) - 输入Tensor。支持类型：complex64、complex128。
        - **N** (int, 可选) - 输出的列数。如果不指定则返回一个方阵(``N=len(x)``)。
        - **increasing** (bool, 可选) - 列幂计算的顺序。如果为True，则从左到右是增加的，否则相反。默认值：False。

    返回：
        Tensor，一个Vandermend矩阵。

    异常：
        - **TypeError** - 如果输入不是上面指定的类型。
        - **ValueError** - 如果 `x` 不是1-D，或者 `N` < 0。
