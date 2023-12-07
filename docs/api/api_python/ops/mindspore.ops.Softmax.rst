mindspore.ops.Softmax
=====================

.. py:class:: mindspore.ops.Softmax(axis=-1)

    .. code-block::
        
        prim = ops.Softmax(axis)
        out = prim(logits)
        
    等价于

    .. code-block::

        ops.softmax_(logits, axis)
        
    更多详情请查看： :func:`mindspore.ops.softmax_` 。
