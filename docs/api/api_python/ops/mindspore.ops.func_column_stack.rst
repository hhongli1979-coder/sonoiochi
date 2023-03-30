mindspore.ops.column_stack
==========================

<<<<<<< HEAD
.. py:function:: mindspore.ops.column_stack(tensors)
=======
.. py:function:: mindspore.ops.column_stack(input)
>>>>>>> upstream/r2.0

    将多个1-D 或2-D Tensor沿着水平方向堆叠成一个2-D Tensor，即按列拼接。2-D Tensor拼接的结果
    仍为2-D Tensor。类似于 :func:`mindspore.ops.hstack`。

    参数：
<<<<<<< HEAD
        - **tensors** (Union[Tensor, tuple, list]) - 多个1-D 或 2-D的Tensor。除了需要拼接的轴外，所有的
=======
        - **input** (Union[Tensor, tuple, list]) - 多个1-D 或 2-D的Tensor。除了需要拼接的轴外，所有的
>>>>>>> upstream/r2.0
          Tensors必须有相同的shape。

    返回：
        将输入Tensor堆叠后的2-D Tensor。

    异常：
<<<<<<< HEAD
        - **TypeError** - 如果 `tensors` 不是 Tensor、list或tuple。
        - **ValueError** - 如果 `tensors` 为空。
=======
        - **TypeError** - 如果 `input` 不是 Tensor、list或tuple。
        - **ValueError** - 如果 `input` 为空。
>>>>>>> upstream/r2.0
