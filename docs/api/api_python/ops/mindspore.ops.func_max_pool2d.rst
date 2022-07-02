mindspore.ops.max_pool2d
========================

.. py:function:: mindspore.ops.max_pool2d(x, kernel_size=1, stride=1, pad_mode="valid", data_format="NCHW", return_indices=False)

    最大池化操作。

    在输入张量上应用 2D 最大池化，可以将其视为 2D 平面的组合。

    通常，输入的shape为 :math:`(N_{in}, C_{in}, H_{in}, W_{in})` ，MaxPool在 :math:`(H_{in}, W_{in})` 维度输出区域最大值。给定 `kernel_size` 为 :math:`ks = (h_{ker}, w_{ker})` 和 `stride` 为 :math:`s = (s_0, s_1)` ，运算如下：

    .. math::
        \text{output}(N_i, C_j, h, w) = \max_{m=0, \ldots, kH-1} \max_{n=0, \ldots, kW-1}
        \text{input}(N_i, C_j, stride[0] \times h + m, stride[1] \times w + n)

    **参数：**

    - **x** (Tensor) - shape为 :math:`(N, C_{in}, H_{in}, W_{in})` 的Tensor。
    - **kernel_size** (Union[int, tuple[int]]) - 指定池化核尺寸大小。由一个整数或者是两个整数组成的tuple，表示高和宽。默认值：1。
    - **stride** (Union[int, tuple[int]]) - 池化操作的移动步长，由一个整数或者是两个整数组成的tuple，表示高和宽上的移动步长。默认值：1。
    - **pad_mode** (str) - 指定池化填充模式，可选值是'same'或'valid'，不区分大小写。默认值：'valid'。

      - **same** - 输出的高度和宽度分别与输入整除 `stride` 后的值相同。
      - **valid** - 在不填充的前提下返回有效计算所得的输出。不满足计算的多余像素会被丢弃。

    - **data_format** (str)：输入和输出的数据格式。可选值为'NHWC'或'NCHW'。默认值：'NCHW'。
    - **return_indices** (bool)：返回 argmax 和最大值。 默认值：False。

    **返回：**
    
    Tensor，shape为 :math:`(N, C_{out}, H_{out}, W_{out})` 。

    **异常：**

    - **TypeError** - `kernel_size` 或 `stride` 既不是int也不是tuple。
    - **TypeError** - `return_indices` 不是bool。
    - **ValueError** - `pad_mode` 既不是'valid'也不是'same'（不区分大小写）。
    - **ValueError** - `data_format` 既不是'NCHW'也不是'NHWC'。
    - **ValueError** - `kernel_size` 或 `stride` 小于1。
    - **ValueError** - `input` 的shape长度不等于4。
