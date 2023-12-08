mindspore.ops.ReduceAll
=======================

.. py:class:: mindspore.ops.ReduceAll(keep_dims=False)

    .. code-block::
        
        prim = ops.ReduceAll(keep_dims)
        out = prim(x, axis)
        
    等价于

    .. code-block::

        ops.reduce_all(x, axis, keep_dims)
        
    更多详情请查看： :func:`mindspore.ops.reduce_all` 。
