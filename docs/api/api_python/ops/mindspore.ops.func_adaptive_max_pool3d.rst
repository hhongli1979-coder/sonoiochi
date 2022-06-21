mindspore.ops.adaptive_max_pool3d
=================================

.. py:function:: mindspore.ops.adaptive_max_pool3d(x, output_size, return_indices=False)

    3维自适应最大值池化。

    对于任何输入大小，输出的大小为D x H x W​，其中输出特征的数量等于输入特征的数量。

    **参数：**

    - **x** (Tensor) - 是个4D或者5D的Tensor，支持的数据类型包括int8，int16，int32，int64，uint8，uint16，uint32，uint64，float16，float32，float64。
    - **output_size** (Union[int, tuple]) - 输出特征图的尺寸为D x H X W，可以诗歌tuple，也可以是单个数D，表示输出尺寸为D x D x D。D，H和W可以是int型整数或者None，其中None表示输出大小与对应的输入的大小相同。
    - **return_indices** (bool) - 如果 `return_indices` 为True，将会输出最大值对应的索引，默认为False。

    **返回：**

    - **y** (Tensor) - Tensor，与输入 `x` 有相同的数据类型和维度大小。
    - **argmax** (Tensor) - Tensor，输出的索引值，其数据类型为int32，并与 `y` 有相同的shape。仅当 `return_indices` 为True的时候才返回该值。 

    **异常：**

    - **TypeError** - 如果 `x` 不是Tensor。
    - **ValueError** - `x` 的维度不是4D或者5D。
    - **ValueError** - `output_size` 的shape不是(3,)。
    - **TypeError** - 如果 `x` 的数据类型不是int8，int16，int32，int64，uint8，uint16，uint32，uint64，float16，float32，float64其中之一。
