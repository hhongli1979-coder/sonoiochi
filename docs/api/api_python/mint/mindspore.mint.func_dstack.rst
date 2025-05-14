mindspore.mint.dstack
=====================

.. py:function:: mindspore.mint.dstack(tensors)

    将多个Tensor沿着第三维度进行堆叠。

    1-D Tensor :math:`(N,)` 重新排列为 :math:`(1,N,1)` ，2-D Tensor :math:`(M,N)` 重新排列为 :math:`(M,N,1)` 。

    参数：
        - **tensors** (Union[list[Tensor], tuple[Tensor]]) - 一个Tensor序列。除了第三个轴外，所有的\
          Tensor必须有相同的shape。如果是1-D或2-D的Tensor，则它们的shape必须相同。

    返回：
        堆叠后的Tensor，其维度至少为3。输出shape与 `numpy.dstack()` 类似。

    异常：
        - **ValueError** - 如果 `tensors` 为空。
