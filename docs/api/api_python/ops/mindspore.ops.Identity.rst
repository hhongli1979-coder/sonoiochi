mindspore.ops.Identity
======================

.. py:class:: mindspore.ops.Identity

    .. code-block::
        
        prim = ops.Identity()
        out = prim(x)
        
    等价于

    .. code-block::

        ops.deepcopy(x)
        
    更多详情请查看： :func:`mindspore.ops.deepcopy` 。
