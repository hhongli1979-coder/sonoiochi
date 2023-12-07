mindspore.ops.CumProd
=====================

.. py:class:: mindspore.ops.CumProd(exclusive=False, reverse=False)

    .. code-block::
        
        prim = ops.CumProd(exclusive, reverse)
        out = prim(x, axis)
        
    等价于

    .. code-block::

        ops.cum_prod(x, axis, exclusive, reverse)
        
    更多详情请查看： :func:`mindspore.ops.cum_prod` 。
