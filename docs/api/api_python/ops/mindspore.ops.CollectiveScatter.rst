mindspore.ops.CollectiveScatter
========================

.. py:class:: mindspore.ops.CollectiveScatter(src_rank=0, group=GlobalComm.WORLD_COMM_GROUP)

    对输入数据切分发送。

    .. note::
        对输入数据均匀切分后，分发到对应的卡上。

    参数：
        - **src_rank** (int) - 表示发送源的进程编号。除发送数据的进程外，存在于所有进程中。
        - **group** (str，可选) - 表示通信域。默认值： ``GlobalComm.WORLD_COMM_GROUP`` 。

    输入：
        - **input_x** (Tensor) - Tensor的shape为 :math:`(x_1, x_2, ..., x_R)` 。

    输出：
        Tensor，Tensor第0维等于输入数据第0维除以`src_rank`，其他shape维度相同
            即 :math:`(x_1/src_rank, x_2, ..., x_R)` 。内容取决于 `root_rank` device的数据。


    样例：

    .. note::
        .. include:: mindspore.ops.comm_note.rst

        该样例需要在多卡环境下运行。
