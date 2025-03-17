mindspore.ops.vstack
====================

.. py:function:: mindspore.ops.vstack(inputs)

    将多个tensor沿着竖直方向进行堆叠。

    参数：
        - **inputs** (Union(List[tensor], Tuple[tensor])) - 一个1-D或2-D tensor序列。除了第一个轴外，所有的tensor必须有相同的shape。如果是1-D tensor，则它们的shape必须相同。

    返回：
        Tensor
