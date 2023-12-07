mindspore.ops.RandpermV2
========================

.. py:class:: mindspore.ops.RandpermV2(seed=0, offset=0, dtype=mstype.int64)

    .. code-block::
        
        prim = ops.RandpermV2(seed, offset, dtype)
        out = prim(n)
        
    等价于

    .. code-block::

        ops.randperm(n, seed, offset, dtype)
        
    更多详情请查看： :func:`mindspore.ops.randperm` 。
