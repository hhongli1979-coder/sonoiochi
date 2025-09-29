mindspore.mint.nn.functional.compress_attention
================================================

.. py:function:: mindspore.mint.nn.functional.compress_attention(query, key, value, scale_factor=1.0, compress_ratio=0.5, head_num=8, seq_len=512, hidden_size=768)

    压缩注意力机制，用于高效的注意力计算。

    参数：
        - **query** (Tensor) - 查询张量，形状为 `[batch_size, head_num, seq_len, hidden_size]`
        - **key** (Tensor) - 键张量，形状为 `[batch_size, head_num, seq_len, hidden_size]`
        - **value** (Tensor) - 值张量，形状为 `[batch_size, head_num, seq_len, hidden_size]`
        - **scale_factor** (float, 可选) - 注意力分数的缩放因子，默认值：1.0
        - **compress_ratio** (float, 可选) - 注意力压缩比例，默认值：0.5
        - **head_num** (int, 可选) - 注意力头数，默认值：8
        - **seq_len** (int, 可选) - 序列长度，默认值：512
        - **hidden_size** (int, 可选) - 隐藏层大小，默认值：768

    返回：
        tuple，包含三个压缩后的张量：
        - **compressed_query** (Tensor) - 压缩后的查询张量
        - **compressed_key** (Tensor) - 压缩后的键张量
        - **compressed_value** (Tensor) - 压缩后的值张量

    异常：
        - **TypeError** - 如果输入参数类型不正确
        - **ValueError** - 如果输入张量形状不匹配

    示例：
        >>> import mindspore as ms
        >>> from mindspore.mint.nn import functional as F
        >>> import numpy as np
        >>>
        >>> # 创建输入张量
        >>> batch_size, head_num, seq_len, hidden_size = 2, 8, 512, 768
        >>> query = ms.Tensor(np.random.randn(batch_size, head_num, seq_len, hidden_size).astype(np.float32))
        >>> key = ms.Tensor(np.random.randn(batch_size, head_num, seq_len, hidden_size).astype(np.float32))
        >>> value = ms.Tensor(np.random.randn(batch_size, head_num, seq_len, hidden_size).astype(np.float32))
        >>>
        >>> # 执行压缩注意力
        >>> compressed_query, compressed_key, compressed_value = F.compress_attention(
        ...     query, key, value, scale_factor=1.0, compress_ratio=0.5
        ... )
        >>>
        >>> print(f"Compressed query shape: {compressed_query.shape}")
        >>> print(f"Compressed key shape: {compressed_key.shape}")
        >>> print(f"Compressed value shape: {compressed_value.shape}")

    注意：
        - 该函数对标 `torch_npu.npu_nsa_compress_attention`
        - 目前仅支持Ascend设备
        - 输入张量的形状必须一致
