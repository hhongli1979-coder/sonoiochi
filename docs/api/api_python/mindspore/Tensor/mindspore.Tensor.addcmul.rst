mindspore.Tensor.addcmul
========================

.. py:method:: mindspore.Tensor.addcmul(tensor1, tensor2, *, value=1)

    执行 `tensor1` `tensor2` 的逐元素相乘，将结果乘以标量值 `value` ，并将其添加到tensor中。

    参数：
        - **tensor1** (Tensor) - 要乘以的Tensor。
        - **tensor2** (Tensor) - 要乘以的Tensor。

    关键字参数：
        - **value** (Number, 可选) - tensor1和tensor2的乘数。默认值：``1``。

    返回：
        Tensor，具有与 `tensor1` * `tensor2` 相同的shape和dtype。

    异常：
        - **TypeError** - 如果 `tensor1` 、 `tensor2` 不是Tensor。
        - **ValueError** - 如果无法将 `tensor1` 广播到 `tensor2`。
        - **ValueError** - 如果无法将 `value` 广播到 `tensor1` * `tensor2`。

    .. py:method:: mindspore.Tensor.addcmul(tensor1, tensor2, value=1)
        :noindex:

    执行Tensor `tensor1` 与Tensor `tensor2` 的逐元素乘积，将结果乘以标量值 `value` ，并将其添加到tensor中。

    参数：
        - **tensor1** (Tensor) - 要乘以的Tensor。
        - **tensor2** (Tensor) - 要乘以的Tensor。
        - **value** (Union[Tensor, Number]) - tensor1 * tensor2的乘数。默认值： ``1`` 。

    返回：
        Tensor，具有与tensor1*tensor2相同的shape和dtype。

    异常：
        - **TypeError** - 如果 `tensor1` 、 `tensor2` 不是Tensor。
        - **TypeError** - 如果输入tensor的dtype不是：float32、float16、int32之一。
        - **TypeError** - 如果 `tensor1` 或 `tensor2` 的dtype不是：float32、float16、int32之一。
        - **TypeError** - 如果 `value` 的dtype不是：float32、float16、int32之一。
        - **ValueError** - 如果无法将 `tensor1` 广播到 `tensor2` 。
        - **ValueError** - 如果无法将 `value` 广播到 `tensor1` * `tensor2` 。
        - **ValueError** - 如果无法将输入tensor广播到 `value*(tensor1*tensor2)` 。