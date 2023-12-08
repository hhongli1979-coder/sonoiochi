mindspore.ops.ReduceMean
========================

.. py:class:: mindspore.ops.ReduceMean(keep_dims=False)

    .. code-block::
        
        prim = ops.ReduceMean(keep_dims)
        out = prim(x, axis)
        
    等价于

    .. code-block::

        ops.reduce_mean(x, axis, keep_dims)
        
    更多详情请查看： :func:`mindspore.ops.reduce_mean` 。
