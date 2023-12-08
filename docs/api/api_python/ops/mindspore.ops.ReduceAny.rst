mindspore.ops.ReduceAny
=======================

.. py:class:: mindspore.ops.ReduceAny(keep_dims=False)

    .. code-block::
        
        prim = ops.ReduceAny(keep_dims)
        out = prim(x, axis)
        
    等价于

    .. code-block::

        ops.reduce_any(x, axis, keep_dims)
        
    更多详情请查看： :func:`mindspore.ops.reduce_any` 。
