mindspore.ops.Eye
=================

.. py:class:: mindspore.ops.Eye

    .. code-block::
        
        prim = ops.Eye()
        out = prim(n, m, dtype)
        
    等价于

    .. code-block::

        ops.eye_(n, m, dtype)
        
    更多详情请查看： :func:`mindspore.ops.eye_` 。
