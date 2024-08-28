mindspore.ops.tensordump\_
=====================

.. py:function:: mindspore.ops.tensordump(file_name, tensor, mode)

    将Tensor保存为Numpy的npy格式的文件。
    在并行的场景下，该算子会保存不同计算卡上的数据分片。
    在昇腾平台的静态图并行模式下，代码 算子A --> 算子B 可能会被编译为 算子A --> 重排算子 --> 算子B。
    注：重排算子指在静态图并行场景中，由于卡间通信，算子切分策略而引入的算子。
    对于 算子A --> 算子B 的情况，算子A计算结果的输出等于算子B的输入。
    然而对于算子A --> 重排算子 --> 算子B这样的情况，由于重排算子的插入，导致算子A的输出不再等价于算子B的输入。
    假设一种情况是算子A的计算结果既作为算子B的输入，也作为tensordump算子的输入。则在该情况下，
    通过设置mode参数可以实现不同的保存数据的需求：
    如果mode参数设置为'out'，保存的数据仅包含算子A的输出。
    如果mode参数设置为'all'，保存的数据将包含算子A的输出以及算子B的输入。
    如果mode参数设置为'in'，保存的数据将仅包含算子B的输入。

    .. note::
        当前该算子不支持在控制流中使用。
        如果当前的并行模式为STAND_ALONE, 参数mode只能设置为'out'。
        如使用该算子时不设置参数mode，其默认值为'out'。
    
    参数：
        - **file_name* (str) - npy文集的保存路径。
        - **tensor* (Tensor) - 输入的张量。
        - **mode* (str) - 控制tensordump行为模式的参数。

    返回：
        无有效返回值，应忽略。

    异常：
        - **TypeError* - `file_name` 不是一个str类型。
        - **TypeError* - `tensor` 不是一个Tensor类型。
        - **TypeError* - `mode` 不是一个str类型。
        - **ValueError* - `mode` 的值不是 ['out', 'in', 'all'] 之中的一个。

        



