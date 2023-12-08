mindspore.ops.ScatterNd
=======================

.. py:class:: mindspore.ops.ScatterNd

    .. code-block::
        
        prim = ops.ScatterNd()
        out = prim(indices, updates, shape)
        
    等价于

    .. code-block::

        ops.scatter_nd(indices, updates, shape)
        
    更多详情请查看： :func:`mindspore.ops.scatter_nd` 。
