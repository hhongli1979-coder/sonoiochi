mindspore.ops.corrcoef
======================

.. py:function:: mindspore.ops.corrcoef(input, indices, axis)
    
    计算皮尔逊积矩相关系数。

    更多细节请参考cov的文档。 相关系数矩阵，R， 和协防差矩阵，C，的关系为：math:`R_{ij} = \frac{ C_{ij} } { \sqrt{ C_{ii} * C_{jj} } }`

    R所有元素的值都在-1和1之间。

    参数：
        - **input** (Union[int, float, bool, tuple, list, Tensor]) - 一个 1-D 或 2-D 包含变量和观察值的array，其中输入的行是变量，列是观察值。

    返回：
        Tensor，输入的皮尔逊积矩相关系数。

    异常：
        - **TypeError** - `input` 的数据类型和上述不符。
