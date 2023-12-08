mindspore.ops.Addcmul
=====================

.. py:class:: mindspore.ops.Addcmul

    .. code-block::
        
        prim = ops.Addcmul()
        out = prim(input, tensor1, tensor2, value)
        
    等价于

    .. code-block::

        ops.addcmul_(input, tensor1, tensor2, value)
        
    更多详情请查看： :func:`mindspore.ops.addcmul_` 。
