mindspore.ops.ReduceMin
=======================

.. py:class:: mindspore.ops.ReduceMin(keep_dims=False)

    .. code-block::
        
        prim = ops.ReduceMin(keep_dims)
        out = prim(x, axis)
        
    等价于

    .. code-block::

        ops.reduce_min(x, axis, keep_dims)
        
    更多详情请查看： :func:`mindspore.ops.reduce_min` 。
