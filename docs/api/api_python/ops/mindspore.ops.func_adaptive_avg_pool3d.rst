mindspore.ops.adaptive_avg_pool3d
=================================

.. py:function:: mindspore.ops.adaptive_avg_pool3d(input, output_size)

    三维自适应平均池化。

    输入tensor的shape为 :math:`(N, C, D_{in}, H_{in}, W_{in})` 或 :math:`(C, D_{in}, H_{in}, W_{in})` 。
    输出的shape为 :math:`(N, C, D_{out}, H_{out}, W_{out})` 或 :math:`(C, D_{out}, H_{out}, W_{out})` ，其中 :math:`D_{out}` 、:math:`H_{out}` 和 :math:`W_{out}`由 `output_size` 指定。

    .. math::
        \begin{array}{ll} \\
            \forall \quad od \in [0,D_{out}-1], oh \in [0,H_{out}-1], ow \in [0,W_{out}-1]\\
            output[od,oh,ow] = \\
            \qquad mean(x[istartD:iendD+1,istartH:iendH+1,istartW:iendW+1])\\
            where,\\
            \qquad istartD= \left\lceil \frac{od * D_{in}}{D_{out}} \right\rceil \\
            \qquad iendD=\left\lfloor \frac{(od+1)* D_{in}}{D_{out}} \right\rfloor \\
            \qquad istartH=\left\lceil \frac{oh * H_{in}}{H_{out}} \right\rceil \\
            \qquad iendH=\left\lfloor \frac{(oh+1) * H_{in}}{H_{out}} \right\rfloor \\
            \qquad istartW=\left\lceil \frac{ow * W_{in}}{W_{out}} \right\rceil \\
            \qquad iendW=\left\lfloor \frac{(ow+1) * W_{in}}{W_{out}} \right\rfloor
        \end{array}

    参数：
        - **input** (Tensor) - 四维或五维输入tensor。
        - **output_size** (Union[int, tuple]) - 返回tensor的最后三维大小 :math:`D_{out}` 、:math:`H_{out}` 和 :math:`W_{out}` 。当为三元tuple时，表示 :math:`(D, H, W)` 。当为int时，表示 :math:`(D, D, D)` 。 数据类型可以是int或 ``None`` ，如果为 ``None``，表示与输入的size相同。

    返回：
        Tensor