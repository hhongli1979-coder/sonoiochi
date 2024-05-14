mindspore.mint.nn.functional.avg_pool2d
=======================================

.. py:function:: mindspore.mint.nn.functional.avg_pool2d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)

    在输入Tensor上应用2D平均池化，输入Tensor可以看作是由一系列2D平面组成的。

    一般地，输入的shape为 :math:`(N, C, H_{in}, W_{in})` ，输出 :math:`(H_{in}, W_{in})` 维度的区域平均值。给定 `kernel_size` 为 :math:`(k_{H}, k_{W})` 和 `stride` ，运算如下：

    .. math::
        \text{output}(N_i, C_j, h, w) = \frac{1}{k_{H} * k_{W}} \sum_{m=0}^{k_{H}-1} \sum_{n=0}^{k_{W}-1}
            \text{input}(N_i, C_j, stride[0] \times h + m, stride[1] \times w + n)

    参数：
        - **input** (Tensor) - 输入shape为 :math:`(N, C, H_{in}, W_{in})` 的Tensor。
        - **kernel_size** (Union[int, tuple[int]]) - 指定池化核尺寸大小，可以是单个整数表示池化核高度和宽度，或者整数tuple分别表示池化核高度和宽度。
        - **stride** (Union[int, tuple[int]]) - 池化操作的移动步长，可以是单个整数表示高度和宽度方向的移动步长，或者整数tuple分别表示高度和宽度方向的移动步长。默认值： `kernel_size` 。
        - **padding** (Union(int, tuple[int])) - 在两侧添加隐式零填充。可以是一个整数表示高度和宽度方向的填充长度，或者包含两个整数的tuple，分别表示高度和宽度方向的填充长度。默认值： ``0`` 。
        - **ceil_mode** (bool) - 如果为 ``True`` ，用ceil代替floor来计算输出的shape。默认值： ``False`` 。
        - **count_include_pad** (bool) - 如果为 ``True`` ，平均计算将包括零填充。默认值： ``True`` 。
        - **divisor_override** (int) - 如果指定了该值，它将在平均计算中用作除数，否则将使用池化区域的大小。默认值： ``0`` ，表示未指定该值。

    返回：
        Tensor，shape为 :math:`(N, C, H_{out}, W_{out})` 。

        .. math::
            \begin{array}{ll} \\
                H_{out} = \frac{H_{in} + 2 \times padding[0] - kernel_size[0]}{stride[0]} + 1 \\
                W_{out} = \frac{W_{in} + 2 \times padding[1] - kernel_size[1]}{stride[1]} + 1
            \end{array}

    异常：
        - **TypeError** - `input` 不是一个Tensor。
        - **TypeError** - `kernel_size` 或 `stride` 既不是int也不是tuple。
        - **TypeError** - `ceil_mode` 或 `count_include_pad` 不是bool。
        - **TypeError** - `divisor_override` 不是int或None。
        - **ValueError** - `input` 的维度不等于4或3。
        - **ValueError** - `kernel_size` 或 `stride` 小于1。
        - **ValueError** - `kernel_size` 或 `stride` 是长度不等于2或1的tuple。
        - **ValueError** - `padding` 不是int或者tuple的长度不等于2或1。
        - **ValueError** - `padding` 的值小于0。
