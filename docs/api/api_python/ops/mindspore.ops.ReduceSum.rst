mindspore.ops.ReduceSum
=======================

.. py:class:: mindspore.ops.ReduceSum(keep_dims=False, skip_mode=False)

    .. code-block::
        
        prim = ops.ReduceSum(keep_dims, skip_mode)
        out = prim(x, axis)
        
    等价于

    .. code-block::

        ops.reduce_sum(x, axis, keep_dims, skip_mode)
        
    更多详情请查看： :func:`mindspore.ops.reduce_sum` 。
