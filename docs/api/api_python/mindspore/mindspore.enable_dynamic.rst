mindspore.enable_dynamic
========================

.. py:function:: mindspore.enable_dynamic(**kwargs)

    用于指定生成参数的动态shape和动态rank。

    .. note::
        - 需要配合jit接口使用，不使用jit装饰器则无法使能动态shape和动态rank功能。
        - 在set_context(mode=GRAPH_MODE)和nn.Cell同时设置的场景下，使用enable_dynamic报错。

    参数：
        - **kwargs** (dict) - 用于指定输入参数的shape。输入类型为Tensor、 tuple[Tensor]或list[Tensor]。如果需要生成指定参数的动态shape，可以设置指定参数shape的部分或者全部维度为None。如果需要生成指定参数的动态rank，可以设置shape为None。

    返回：
        函数，返回一个函数。
