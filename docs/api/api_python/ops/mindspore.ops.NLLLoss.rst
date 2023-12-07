mindspore.ops.NLLLoss
=====================

.. py:class:: mindspore.ops.NLLLoss(reduction='mean', ignore_index=-100)

    .. code-block::
        
        prim = ops.NLLLoss(reduction, ignore_index)
        out = prim(logits, labels, weight)
        
    等价于

    .. code-block::

        ops.nll_loss_(logits, labels, weight, reduction, ignore_index)
        
    更多详情请查看： :func:`mindspore.ops.nll_loss_` 。
