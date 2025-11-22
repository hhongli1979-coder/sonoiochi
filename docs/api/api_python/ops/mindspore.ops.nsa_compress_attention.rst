mindspore.ops.nsa_compress_attention
=====================================

.. py:function:: mindspore.ops.nsa_compress_attention(query, key, value, scale_value, head_num, compress_block_size, compress_stride, select_block_size, select_block_count, topk_mask=None, atten_mask=None, actual_seq_qlen=None, actual_cmp_seq_kvlen=None, actual_sel_seq_kvlen=None)

    使用NSA Compress Attention算法进行注意力压缩计算（Ascend）。

    说明：
        - Ascend 平台下内部布局固定为 "TND"。
        - `actual_seq_qlen`, `actual_cmp_seq_kvlen`, `actual_sel_seq_kvlen` 采用前缀和模式。
        - `compress_block_size`, `compress_stride`, `select_block_size` 必须是16的整数倍。
        - `compress_block_size >= compress_stride`
        - `select_block_size >= compress_block_size`
        - `select_block_size % compress_stride == 0`

    参数：
        - **query** (Tensor) - 查询张量，形状为 `(T, N, D)`，数据类型为 float16 或 bfloat16。必选参数。
        - **key** (Tensor) - 键张量，形状为 `(T, N, D)`，数据类型为 float16 或 bfloat16。必选参数。
        - **value** (Tensor) - 值张量，形状为 `(T, N, D)`，数据类型为 float16 或 bfloat16。必选参数。
        - **scale_value** (float) - 注意力分数的缩放因子。必选参数。
        - **head_num** (int) - 注意力头数。必选参数。
        - **compress_block_size** (int) - 压缩滑窗大小。必选参数。
        - **compress_stride** (int) - 相邻滑窗间距。必选参数。
        - **select_block_size** (int) - 选择块大小。必选参数。
        - **select_block_count** (int) - 选择块个数。必选参数。
        - **topk_mask** (Tensor, 可选) - TopK掩码张量，形状为 `(S, S)`，数据类型为 bool。默认值： ``None``。
        - **atten_mask** (Tensor, 可选) - 注意力掩码张量，形状为 `(S, S)`，数据类型为 bool。默认值： ``None``。
        - **actual_seq_qlen** (tuple[int], 必选) - 批次query序列长度（前缀和）。
        - **actual_cmp_seq_kvlen** (tuple[int], 必选) - 批次compress KV序列长度（前缀和）。
        - **actual_sel_seq_kvlen** (tuple[int], 必选) - 批次select KV序列长度（前缀和）。

    返回：
        tuple，包含四个张量：
        - **attention_out** (Tensor) - 注意力输出张量，与 `query` 的形状和数据类型一致。
        - **topk_indices_out** (Tensor) - TopK索引张量，形状为 `(T, N, select_block_count)`，数据类型为 int32。
        - **softmax_max_out** (Tensor) - Softmax计算的Max中间结果，形状为 `(T, N, 8)`，数据类型为 float32。
        - **softmax_sum_out** (Tensor) - Softmax计算的Sum中间结果，形状为 `(T, N, 8)`，数据类型为 float32。

    异常：
        - **TypeError** - 如果输入参数类型不正确。
        - **ValueError** - 如果输入张量形状或参数不满足约束。

    支持平台：
        ``Ascend``
