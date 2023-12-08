mindspore.ops.Cummin
====================

.. py:class:: mindspore.ops.Cummin(axis)

    .. code-block::
        
        prim = ops.Cummin(axis)
        out = prim(input)
        
    等价于

    .. code-block::

        ops.cummin_(input, axis)
        
    更多详情请查看： :func:`mindspore.ops.cummin_` 。
