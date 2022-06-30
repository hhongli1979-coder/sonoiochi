mindspore.dataset.transforms.PadEnd
===================================

.. py:class:: mindspore.dataset.transforms.PadEnd(pad_shape, pad_value=None)

    根据入参`pad_shape`将输入Tensor填充至指定形状，其中`pad_shape`的阶数（坐标轴数量）需要与输入Tensor的阶数一致。

    **参数：**

    - **pad_shape** (list(int)) - 指定填充的shape。形状设置为'None'时将不会被填充，某一维度上设置的数值小于原始值时，该维度上的元素将被截断。
    - **pad_value** (Union[str, bytes, int, float, bool], 可选) - 用于填充的值。默认值：None，表示不指定填充值。
      当指定为默认值，输入Tensor为数值型时默认填充0，输入Tensor为字符型时填充空字符串。

    **异常：**
      
    - **TypeError** - 参数 `pad_shape` 的类型不为list。
    - **TypeError** - 参数 `pad_value` 的类型不为str、float、bool、int或bytes。
    - **TypeError** - 参数 `pad_shape` 的元素类型不为int。
    - **ValueError** - 参数 `pad_shape` 的元素不为正数。


    
