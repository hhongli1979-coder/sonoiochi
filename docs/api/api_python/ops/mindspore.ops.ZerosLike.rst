mindspore.ops.ZerosLike
=======================

.. py:class:: mindspore.ops.ZerosLike

    .. code-block::
        
        prim = ops.ZerosLike()
        out = prim(x)
        
    等价于

    .. code-block::

        ops.zeros_like_(x)
        
    更多详情请查看： :func:`mindspore.ops.zeros_like_` 。
