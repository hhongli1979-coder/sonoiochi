mindspore.ops.LogSoftmax
========================

.. py:class:: mindspore.ops.LogSoftmax(axis=-1)

    .. code-block::
        
        prim = ops.LogSoftmax(axis)
        out = prim(logits)
        
    等价于

    .. code-block::

        ops.log_softmax(logits, axis)
        
    更多详情请查看： :func:`mindspore.ops.log_softmax` 。
