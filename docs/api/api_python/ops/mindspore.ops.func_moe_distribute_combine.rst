mindspore.ops.moe_distribute_combine
====================================

.. py:function:: mindspore.ops.moe_distribute_combine(expand_x, expert_ids, expand_idx, ep_send_counts, expert_scales, ep_world_size, ep_rank_id, moe_expert_num, tp_send_counts=None, x_active_mask=None, activate_scale=None, weight_scale=None, group_list=None, expand_scales=None, group_ep=None, group_tp=None, tp_world_size=0, tp_rank_id=0, expert_shard_type=0, global_bs=0, out_dtype=0, common_quant_mode=0, group_list_type=0)

    当存在TP域通信时，先进行ReduceScatterV通信，再进行AlltoAllV通信，最后将接收的数据整合；
    当不存在TP域通信时，进行AlltoAllV通信，最后将接收的数据进行加权求和。
    
    .. warning::
        - 仅支持 Atlas A2/A3 系列产品。        

    参数：
        - **expand_x** (Tensor) - 根据 `expert_ids` 进行扩展过的token特征。对应moe_distribute_dispatch中的 `expand_x` 输出。数据类型是float16或bfloat16，shape为 :math:`(A, H)`。
        - **expert_ids** (Tensor) - 每个token的topK个专家索引。数据类型是int32，shape为 :math:`(BS, K)`。
        - **expand_idx** (Tensor) - 对应moe_distribute_dispatch中的 `expand_idx` 输出。数据类型是int32，shape为 :math:`(BS*K,)`。
        - **ep_send_counts** (Tensor) - 对应moe_distribute_dispatch中的 `ep_recv_counts` 输出。数据类型是int32。
            - Altas A2: shape为 :math:`(moe_expert_num + 2 * global_bs * K * serverNum, )`。
            - Altas A3: shape为 :math:`(ep_world_size * max(tp_world_size, 1) * localExpertNum, )`。
        - **expert_scales** (Tensor) - 每个token的topK个专家的权重。数据类型是float32，shape为 :math:`(BS, K)`。
        - **ep_world_size** (int) - EP通信域size。
            - Altas A2: 取值支持16、32、64
            - Altas A3: 取值支持8、16、32、64、128、144、256、288。
        - **ep_rank_id** (int) - EP域本卡Id。
        - **moe_expert_num** (int) - MoE专家数量。取值范围:math:`(0, 512]`，并且满足:math:`moe_expert_num % (ep_world_size - shared_expert_num) = 0`。
        - **tp_send_counts** (Tensor, 可选) - 对应moe_distribute_dispatch中的 `tp_recv_counts` 输出。数据类型是int32。默认 ``None`` 。
            - Altas A2: 当前不支持TP域通信。
            - Altas A3: shape为 :math:`(tp_world_size,)`，数据类型是int32。
        - **x_active_mask** (Tensor, 可选) - 预留参数，当前版本不支持。默认 ``None`` 。
        - **activation_scale** (Tensor, 可选) - 预留参数，当前版本不支持。默认 ``None`` 。
        - **weight_scale** (Tensor, 可选) - 预留参数，当前版本不支持。默认 ``None`` 。
        - **group_list** (Tensor, 可选) - 预留参数，当前版本不支持。默认 ``None`` 。
        - **expand_scales** (Tensor, 可选) - 对应moe_distribute_dispatch中的 `expand_scales` 输出。默认 ``None`` 。
            - Altas A2: shape为 :math:`(A,)`，数据类型是float32。
            - Altas A3: 预留参数，当前版本不支持。
        - **group_ep** (str, 可选) - EP通信域名称，不能和 `group_tp` 相同。默认 ``None`` 。
        - **group_tp** (str, 可选) - TP通信域名称。默认 ``None`` 。
            - Altas A2: 当前版本不支持。
            - Altas A3: 不能和 `group_ep` 相同。
        - **tp_world_size** (int, 可选) - TP通信域size。默认 ``0`` 。
            - Altas A2: 当前版本不支持。
            - Altas A3: 取值范围 :math:`[0, 2]`，0和1表示无tp域通信，有tp域通信时仅支持2。
        - **tp_rank_id** (int, 可选) - TP域本卡Id。默认 ``0`` 。
        - **expert_shard_type** (int, 可选) - 表示共享专家卡分布类型。默认 ``0`` 。
            - Altas A2: 当前版本不支持。
            - Altas A3: 当前仅支持传0，表示共享专家卡排在MoE专家卡前面。
        - **shared_expert_num** (int, 可选) - 表示共享专家数量，一个共享专家可以复制部署到多个卡上。默认 ``0`` 。
            - Altas A2: 当前版本不支持。
            - Altas A3: 当前版本只支持1。
        - **shared_expert_rank_num** (int, 可选) - 表示共享专家卡数量。默认 ``0`` 。
            - Altas A2: 当前版本不支持。
            - Altas A3: 当前取值范围 :math:`[0, epWorldSize - 1)`，不为0时需满足 :math:`epWorldSize % sharedExpertRankNum = 0`。
        - **global_bs** (int, 可选) - EP域全局的batch size大小。默认 ``0`` 。
            - Altas A2: 当每个rank的 `BS` 不同时，传入 :math:`256 * ep_world_size`；当每个rank的BS相同时，支持取值0或 :math:`BS * ep_world_size`。
            - Altas A3: 支持取值0或 :math:`BS * ep_world_size`。
        - **out_dtype** (int, 可选) - 用于指定输出x的数据类型，预留参数，当前版本不支持。默认 ``0`` 。
        - **common_quant_mode** (int, 可选) - 通信量化类型，预留参数，当前版本不支持。默认 ``0`` 。
        - **group_list_type** (int, 可选) - `group_list` 格式，预留参数，当前版本不支持。默认 ``0`` 。
        
    返回：
        shape为 :math:`(BS, H)` 的Tensor，数据类型与输入 `expand_x` 相同。

    约束：
        - 需要与ops.moe_distribute_dispatch组合使用。
        - `A`: 表示本卡需要分发的最大token数量，取值范围如下：
            - 对于共享专家，要满足 :math:`A = BS * ep_world_size * shared_expert_num / shared_expert_rank_num`。
            - 对于MoE专家，当 `global_bs` 为0时，要满足:math:`A >= BS * ep_world_size * min(localExpertNum, K)`
              当 `global_bs` 非0时，要满足:math:`A >= global_bs * min(localExpertNum, K)`。
        - `H`: 表示 `hidden_size` 隐藏层大小。
            - Atlas A2: 取值范围:math:`(0, 7168]`，且保证是32的整数倍。
            - Atlas A3: 取值为7168。
        - `BS`: 表示batch sequence size，即本卡最终输出的token数量。
            - Atlas A2: 取值范围为:math:`(0, 256]`。
            - Atlas A3: 取值范围为:math:`(0, 512]`。
        - `K`: 表示选取topK个专家，取值范围为:math:`0 < K ≤ 8` 同时满足:math:`0 < K ≤ moe_expert_num`。
        - `serverNum` 表示服务器的节点数，取值只支持2、4、8。
        - `localExpertNum`: 示本卡专家数量。
            - 对于共享专家卡，:math:`localExpertNum = 1`。
            - 对于MoE专家卡，:math:`localExpertNum = moe_expert_num / (ep_world_size - shared_expert_rank_num)`，:math:`localExpertNum > 1` 时，不支持TP域通信。
        - `HCCL_BUFFSIZE`: 调用本接口前需检查 `HCCL_BUFFSIZE` 环境变量取值是否合理，该环境变量表示单个通信域占用内存大小，默认为200MB。
            - Atlas A2: :math:`>= 2 * (BS * ep_world_size * min(localExpertNum, K) * H * sizeof(uint16) + 2MB)`。
            - Atlas A3: 要求:math:`>= 2`且满足:math:`1024 ^ 2 * (HCCL_BUFFSIZE - 2) / 2 >= (BS * 2 * (H + 128) * (ep_world_size * localExpertNum + K + 1)`。
        - 通信域使用约束：
            - 一个模型中的moe_distribute_combine仅支持相同EP通信域，且该通信域中不允许有其他算子。
            - 一个模型中的moe_distribute_combine仅支持相同TP通信域或都不支持TP通信域，有TP通信域时该通信域中不允许有其他算子。
