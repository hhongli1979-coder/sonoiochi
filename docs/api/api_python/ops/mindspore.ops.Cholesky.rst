mindspore.ops.Cholesky
======================

.. py:class:: mindspore.ops.Cholesky(upper=False)

    .. code-block::
        
        prim = ops.Cholesky(upper)
        out = prim(input_x)
        
    等价于

    .. code-block::

        ops.cholesky_(input_x, upper)
        
    更多详情请查看： :func:`mindspore.ops.cholesky_` 。
