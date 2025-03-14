mindspore.ops.unsorted_segment_max
==================================

.. py:function:: mindspore.ops.unsorted_segment_max(x, segment_ids, num_segments)

    沿分段计算输入tensor的最大值。

    unsorted_segment_max的计算过程如下图所示：

    .. image:: UnsortedSegmentMax.png

    .. math::

        \text { output }_i=\text{max}_{j \ldots} \text { data }[j \ldots]

    :math:`max` 返回元素 :math:`j...` 中的最大值，其中 :math:`segment\_ids[j...] == i` 。

    .. note::
        - 如果 `segment_ids` 中不存在segment_id `i` ，则将使用 `x` 的数据类型的最小值填充输出 `output[i]` 。
        - `segment_ids` 必须是一个非负tensor。

    参数：
        - **x** (Tensor) - 输入tensor。
        - **segment_ids** (Tensor) - 用于指示每个元素所属段的标签。
        - **num_segments** (Union[int, Tensor], 可选) - 分段数量。

    返回：
        Tensor
