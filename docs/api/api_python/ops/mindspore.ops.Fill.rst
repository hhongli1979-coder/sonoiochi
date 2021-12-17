mindspore.ops.Fill
==================

.. py:class:: mindspore.ops.Fill()

    创建一个指定shape的Tensor,并用指定值填充。

    **输入：**

    - **type** (mindspore.dtype) - 指定输出Tensor的数据类型。数据类型只支持Bool和`Numeric <https://www.mindspore.cn/docs/api/en/master/api_python/mindspore.html#mindspore.dtype>`_。
    - **shape** (tuple) - 指定输出Tensor的shape。数值只支持int类型。
    - **value** (scalar) - 用来填充输出Tensor的值。数据类型只支持Bool和Numeric。

    **输出：**

    Tensor。

    **异常：**

    **TypeError** - `shape` 不是元组。

    **支持平台：**

    ``Ascend`` ``GPU`` ``CPU``

    **样例：**

    >>> fill = ops.Fill()
    >>> output = fill(mindspore.float32, (2, 2), 1)
    >>> print(output)
    [[1. 1.]
     [1. 1.]]
    >>> output = fill(mindspore.float32, (3, 3), 0)
    >>> print(output)
    [[0. 0. 0.]
     [0. 0. 0.]
     [0. 0. 0.]]
    