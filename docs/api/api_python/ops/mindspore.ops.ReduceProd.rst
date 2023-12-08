mindspore.ops.ReduceProd
========================

.. py:class:: mindspore.ops.ReduceProd(keep_dims=False)

    .. code-block::
        
        prim = ops.ReduceProd(keep_dims)
        out = prim(x, axis)
        
    等价于

    .. code-block::

        ops.reduce_prod(x, axis, keep_dims)
        
    更多详情请查看： :func:`mindspore.ops.reduce_prod` 。
