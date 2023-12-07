mindspore.ops.Concat
====================

.. py:class:: mindspore.ops.Concat(axis=0)

    .. code-block::
        
        prim = ops.Concat(axis)
        out = prim(x)
        
    等价于

    .. code-block::

        ops.concat_(x, axis)
        
    更多详情请查看： :func:`mindspore.ops.concat_` 。
