.. py:class:: mindspore.ops.Reduce(dest_rank, op=ReduceOp.SUM, group=GlobalComm.WORLD_COMM_GROUP)

    规约指定通信组中的张量，并将规约结果发送到目标为dst的进程中。

    .. note::
        只有目标为dest_rank的进程才会收到规约操作后的输出。
        其他进程只得到一个形状为[1]的张量，且该张量没有数学意义。

    参数：
        - **dest_rank** (int) - 指定接收输出的目标进程编号，只有该进程会接收规约操作后的输出结果。
        - **op** (str, 可选) - 指定用于元素的规约操作，如SUM和MAX。默认值： ``ReduceOp.SUM`` 。
        - **group** (str，可选) - 要处理的通信组。默认值： ``GlobalComm.WORLD_COMM_GROUP`` 。

    输入：
        - **input_x** (Tensor) - Tensor的shape为 :math:`(x_1, x_2, ..., x_R)` 。

    输出：
        Tensor，数据类型与输入的 `tensor` 一致，shape为 :math:`(x_1, x_2, ..., x_R)`。

    样例：


    .. note::
        .. include:: mindspore.ops.comm_note.rst

        该样例需要在多卡环境下运行。
