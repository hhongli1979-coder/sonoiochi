mindspore.mint.isin
===================

.. py:function:: mindspore.mint.isin(elements, test_elements, *, assume_unique=False, invert=False):

    判断 `elements` 中的每个元素是否在 `test_elements` 中。返回一个bool类型的Tenosr，其shape和 `elements` 一致。若元素在 `test_elements` 中，则对应位置的值为True，否则为False。

    .. note::
        - `elements` 或 `test_elements` 可以为标量，但不可同时为标量。
        - `elements` 和 `test_elements` 都是Tensor时，仅支持pynative模式。
        - 对于Atlas训练产品， `elements` 或 `test_elements` 是float32类型时，会降低精度至float16进行计算，导致精度问题。

    参数：
        - **elements** (Union[Tensor, number]) - 输入元素。
        - **test_elements** (Union[Tensor, number]) - 用于测试每个输入元素的值。
    
    关键字参数：
        - **assume_unique** (bool，可选) - 如果为True，且 `elements` 和 `test_elements` 都包含唯一元素，可以加快计算。默认值： ``False`` 。
        - **invert** (bool，可选) - 如果为True，返回反转的bool Tensor，表示若元素在 `test_elements` 中，其在输出Tensor中对应位置的值为 ``False``。默认值： ``False`` 。

    返回：
        一个bool类型的Tensor，其shape与 `elements` 相同。若元素在 `test_elements` 中，则对应位置的值为 ``True``，否则为 ``False``。
