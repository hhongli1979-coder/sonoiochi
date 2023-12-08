mindspore.ops.CeLU
==================

.. py:class:: mindspore.ops.CeLU(alpha=1.0)

    .. code-block::
        
        prim = ops.CeLU(alpha)
        out = prim(x)
        
    等价于

    .. code-block::

        ops.celu_(x, alpha)
        
    更多详情请查看： :func:`mindspore.ops.celu_` 。
