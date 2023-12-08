mindspore.ops.Assign
====================

.. py:class:: mindspore.ops.Assign

    .. code-block::
        
        prim = ops.Assign()
        out = prim(variable, value)
        
    等价于

    .. code-block::

        ops.assign(variable, value)
        
    更多详情请查看： :func:`mindspore.ops.assign` 。
