mindspore.ops.LinearSumAssignment
==================

.. py:class:: mindspore.ops.LinearSumAssignment

    解决线性和分配问题（指派问题）。
    
    更多详情请查看： :func:`mindspore.ops.linear_sum_assignment` 。

    输入：
        - **cost_matrix** (Tensor) - 2维代价矩阵。其shape为:math:`(M, N)` , 类型为float16, float32, float64。
        - **dimension_limit** (Tensor) - 0维布尔张量。 用来限制cost_matrix第一维的实际大小。用来优化Padding场景。
        - **maximize** (Tensor) - 0维布尔张量。为True则计算最大权值匹配。

    输出：
        由 `row_idx` 和 `col_idx` 组成的tuple。

        - **row_idx** (Tensor) - 指派问题的行索引。其shape为:math:`(1, N)`, 其中N为cost_matrix维度较小值。
        - **indices** (Tensor) - 指派问题的列索引。其shape为:math:`(1, N)`, 其中N为cost_matrix维度较小值。
