mindspore.ops.pad
=================

.. py:function:: mindspore.ops.pad(input_x, paddings)

    根据参数 `paddings` 对输入进行填充。

    输出Tensor使用0值填充，输出Tensor的shape计算公式如下：

    .. math::
        \begin{aligned}
            &\text{ input_x_shape} = (N_{1},N_{2},...,N_{n}) \\
            &\begin{aligned}
                \text{output_shape = }(&N_{1}+paddings[0,0]+paddings[0,1], \\
                                 & N_{2}+paddings[1,0]+paddings[1,1], \\
                                 &... , \\
                                 & N_{n}+paddings[n-1,0]+paddings[n-1,1])
            \end{aligned}
        \end{aligned}

    .. note::
        仅当 `paddings` 是list或者tuple且 `input_x` 非动态shape时，支持 `paddings` 里存在负数值。

    **参数：**

    - **input_x** (Tensor) - 输入Tensor。
    - **paddings** (Union[list, tuple, Tensor]) - 填充大小，如果 `paddings` 是list(tuple)，则list(tuple)的长度为N，其中N表示 `input_x` 的rank，list(tuple)中的每个元素都是一个包含2个整数的list(tuple)。如果 `paddings` 是Tensor，其shape为(N, 2)，数据类型是int32或者int64。对于输入Tensor的第 `D` 个维度，paddings[D, 0]表示输入Tensor的第 `D` 维度前面要扩展（如果该值大于0）或裁剪（如果该值小于0）的大小，paddings[D, 1]表示在输入Tensor的第 `D` 个维度后面要扩展（如果该值大于0）或裁剪（如果该值小于0）的大小。在GPU或者CPU上运行时， `paddings` 必须是list或者tuple。

    **返回：**

    填充后的Tensor。

    **异常：**

    - **TypeError** - `input_x` 不是Tensor。
    - **TypeError** - `paddings` 不是list，tuple或者Tensor。
    - **TypeError** - 在GPU或者CPU上运行时， `paddings` 不是list或者tuple。
    - **TypeError** - `paddings` 的数据类型非int32或者int64。
    - **ValueError** - `paddings` 的shape不是 :math:`(N, 2)` ，其中N表示 `input_x` 的rank。
    - **ValueError** - 当 `input_x` 为动态shape时， `paddings` 是list或者tuple并且包含负数值。
