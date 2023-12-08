mindspore.ops.CumSum
====================

.. py:class:: mindspore.ops.CumSum(exclusive=False, reverse=False)

    .. code-block::
        
        prim = ops.CumSum(exclusive, reverse)
        out = prim(x, axis)
        
    等价于

    .. code-block::

        ops.cum_sum(x, axis, exclusive, reverse)
        
    更多详情请查看： :func:`mindspore.ops.cum_sum` 。
