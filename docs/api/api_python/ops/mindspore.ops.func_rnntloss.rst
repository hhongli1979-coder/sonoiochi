mindspore.ops.rnntloss
==================

.. py:function:: mindspore.ops.rnntloss(blank_label, acts, labels, input_lengths, label_lengths)

    基于网络的softmax输出计算其RNNTLoss和反向梯度。

    .. note::
        结合ReverseV2算子可以得到一个反对角线为1的Tensor，但是目前ReverseV2算子只支持Ascend和GPU平台。

    **参数：**

    - **blank_label** (int) - blank_label。仅支持常量值，默认为0。
    - **acts** (mindspore.dtype) - 指定返回Tensor的列数。数据类型必须是 `float16 <https://www.mindspore.cn/docs/zh-CN/master/api_python/mindspore/mindspore.dtype.html#mindspore.dtype>`_ 或 `float32 <https://www.mindspore.cn/docs/zh-CN/master/api_python/mindspore/mindspore.dtype.html#mindspore.dtype>`_ 。
    - **labels** (mindspore.dtype) - 指定返回Tensor的数据类型。数据类型必须是 `int32 <https://www.mindspore.cn/docs/zh-CN/master/api_python/mindspore/mindspore.dtype.html#mindspore.dtype>`_ 。
    - **input_lengths** (mindspore.dtype) - 指定返回Tensor的数据类型。数据类型必须是 `int32 <https://www.mindspore.cn/docs/zh-CN/master/api_python/mindspore/mindspore.dtype.html#mindspore.dtype>`_ 。
    - **label_lengths** (mindspore.dtype) - 指定返回Tensor的数据类型。数据类型必须是 `int32 <https://www.mindspore.cn/docs/zh-CN/master/api_python/mindspore/mindspore.dtype.html#mindspore.dtype>`_ 。

    **返回：**

    Tensor，主对角线上为1，其余的元素为0。它的shape由 `n` 和 `m` 指定。数据类型由 `t` 指定。

    **异常：**

    - **TypeError** - `m` 或 `n` 不是int。
    - **ValueError** - `m` 或 `n` 小于1。
