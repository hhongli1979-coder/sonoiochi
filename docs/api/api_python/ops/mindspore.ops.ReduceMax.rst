mindspore.ops.ReduceMax
=======================

.. py:class:: mindspore.ops.ReduceMax(keep_dims=False)

    .. code-block::
        
        prim = ops.ReduceMax(keep_dims)
        out = prim(x, axis)
        
    等价于

    .. code-block::

        ops.reduce_max(x, axis, keep_dims)
        
    更多详情请查看： :func:`mindspore.ops.reduce_max` 。
