mindspore.ops.Range
===================

.. py:class:: mindspore.ops.Range(maxlen=1000000)

    .. code-block::
        
        prim = ops.Range(maxlen)
        out = prim(start, limit, delta)
        
    等价于

    .. code-block::

        ops.range(start, limit, delta, maxlen)
        
    更多详情请查看： :func:`mindspore.ops.range` 。
