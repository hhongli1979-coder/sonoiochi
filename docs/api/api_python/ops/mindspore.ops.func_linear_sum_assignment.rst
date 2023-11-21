mindspore.ops.linear_sum_assignment
==================

.. py:function:: mindspore.ops.linear_sum_assignment(cost_matrix, maximize, dimension_limit=Tensor(sys.maxsize))

    解决线性和分配问题（指派问题）。

    .. math::
        指派问题有如下表示：
        min\sum_{i}^{} \sum_{j}^{} C_{i,j} X_{i,j} 
        
    其中, C表示代价矩阵; X_{i,j} = 1 表示列j被指派给了行i。

    参数：
        - **cost_matrix** (Tensor) - 2维代价矩阵。其shape为:math:`(M, N)` , 类型为float16, float32, float64。
        - **maximize** (Tensor) - 0维布尔张量。为True则计算最大权值匹配。
        - **dimension_limit** (Tensor) - 0维布尔张量。 用来限制cost_matrix第一维的实际大小。用来优化Padding场景。默认值表示没有限制。

    返回：
        由 `row_idx` 和 `col_idx` 组成的tuple。

        - **row_idx** (Tensor) - 指派问题的行索引。其shape为:math:`(1, N)`, 其中N为cost_matrix维度较小值。
        - **indices** (Tensor) - 指派问题的列索引。其shape为:math:`(1, N)`, 其中N为cost_matrix维度较小值。

    异常：
        - **TypeError** - 如果 `cost_matrix` 的数据类型不是float16, float32, float64。
        - **TypeError** - 如果 `maximize` 的数据类型不是bool。
        - **TypeError** - 如果 `dimension_limit` 的数据类型不是int64。
        - **ValueError** - 如果 `cost_matrix` 的矩阵维度不为2。
        - **ValueError** - 如果 算子输入数量不为3。