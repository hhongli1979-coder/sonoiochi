mindspore.ops.Addcdiv
=====================

.. py:class:: mindspore.ops.Addcdiv

    .. code-block::
        
        prim = ops.Addcdiv()
        out = prim(input, tensor1, tensor2, value)
        
    等价于

    .. code-block::

        ops.addcdiv_(input, tensor1, tensor2, value)
        
    更多详情请查看： :func:`mindspore.ops.addcdiv_` 。
