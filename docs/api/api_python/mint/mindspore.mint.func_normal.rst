mindspore.mint.normal
=======================

.. py:function:: mindspore.mint.normal(mean, std, size=None, generator=None)

    根据正态（高斯）随机数分布生成随机数。

    参数：
        - **mean** (Union[float, Tensor]) - 每个元素的均值。
        - **std** (Union[float, Tensor]) - 每个元素的标准差。
        - **size** (tuple) - 当mean和std为常量时，指定输出shape。默认值:  ``None``。
        - **generator** (generator) - MindSpore随机种子。默认值： ``None``。

    返回：
        Tensor，输出tensor的shape和mean的shape相同，或者在mean和std为常量时，shape为size。
