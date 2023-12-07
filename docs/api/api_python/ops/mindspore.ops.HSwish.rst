mindspore.ops.HSwish
====================

.. py:class:: mindspore.ops.HSwish

    .. code-block::
        
        prim = ops.HSwish()
        out = prim(x)
        
    等价于

    .. code-block::

        ops.hardswish_(x)
        
    更多详情请查看： :func:`mindspore.ops.hardswish_` 。
