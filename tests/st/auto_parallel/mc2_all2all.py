import numpy as np
import mindspore.common.dtype as mstype
import mindspore.nn as nn
from mindspore.ops import operations as P
from mindspore import ops
import mindspore.communication.management as D
from mindspore import context
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer, Tensor

class AlltoAllAllGatherBatchMatMulWithoutSiLU(nn.Cell):
    def __init__(self, dp, ep, mp, en, M, hidden_size, capacity):
        super(AlltoAllAllGatherBatchMatMulWithoutSiLU, self).__init__()
        self.dp = dp
        self.ep = ep
        self.mp = mp
        self.en = en
        self.M = M
        self.hidden_size = hidden_size
        self.capacity = capacity
        self.dp_moe = self.dp // self.ep
        self.stride_slice_ep_mp = P.StridedSlice().shard(((self.dp_moe, self.ep, 1, self.mp, 1),))
        self.stride_slice_ep = P.StridedSlice().shard(((self.dp_moe, self.ep, 1, 1, 1),))
        self.weight = \
            Parameter(initializer('normal', [self.en//self.ep] + [self.M//self.mp, self.hidden_size], mstype.float16))
        self.reshape = P.Reshape()
        self.batchmatmul = P.BatchMatMul()
        # self.silu = P._inner_ops.SiLU()

    def construct(self, x):
        # group-wise a2a
        output = self.stride_slice_ep_mp(x, (0, 0, 0, 0, 0),
                                         (self.dp_moe, self.en, self.ep, self.capacity, self.hidden_size),
                                         (1, 1, 1, 1, 1))
        output = self.stride_slice_ep(output, (0, 0, 0, 0, 0),
                                      (self.dp_moe, self.en, self.ep, self.capacity, self.hidden_size),
                                      (1, 1, 1, 1, 1))
        output = self.reshape(output, (-1, self.hidden_size))
        output = self.batchmatmul(output, self.weight)
        return output

class AlltoAllAllGatherBatchMatMulWithSiLU(nn.Cell):
    def __init__(self, network):
        super(AlltoAllAllGatherBatchMatMulWithSiLU, self).__init__()
        self.network = network
        #self.silu = P._inner_ops.SiLU()
        self.silu = ops.silu()

    def construct(self, x):
        output = self.network(x)
        output = self.silu(output)

class BatchMatMulReduceScatterAlltoAll(nn.Cell):
    def __init__(self, dp, ep, mp, en, M, hidden_size, capacity):
        super(BatchMatMulReduceScatterAlltoAll, self).__init__()
        self.dp = dp
        self.ep = ep
        self.mp = mp
        self.en = en
        self.M = M
        self.hidden_size = hidden_size
        self.capacity = capacity
        self.dp_moe = self.dp // self.ep
        self.stride_slice_ep_mp = P.StridedSlice().shard(((self.dp_moe, self.ep, 1, self.mp, 1),))
        self.stride_slice_dp_mp = P.StridedSlice().shard(((self.dp_moe, 1, self.ep, self.mp, 1),))
        self.weight = \
            Parameter(initializer('normal', [self.en//self.ep] + [self.hidden_size, self.M//self.mp], mstype.float16))
        self.reshape = P.Reshape()
        self.batchmatmul = P.BatchMatMul()

    def construct(self, x):
        output = self.batchmatmul(x, self.weight)
        output = self.reshape(output, (self.dp_moe, self.en, self.ep, -1, self.hidden_size))
        # reducescatter
        output = self.stride_slice_ep_mp(output, (0, 0, 0, 0, 0),
                                         (self.dp_moe, self.en, self.ep, self.capacity, self.hidden_size),
                                         (1, 1, 1, 1, 1))
        # alltoall
        output = self.stride_slice_dp_mp(output, (0, 0, 0, 0, 0),
                                         (self.dp_moe, self.en, self.ep, self.capacity, self.hidden_size),
                                         (1, 1, 1, 1, 1))
        return output



def test_all_to_all_all_gather_batchmatmul_without_silu():
    '''
    Feature: MC2 fusion
    Description: Test alltoall-allgather-batchmatmul fusion in forward
    Expectation: Run success
    '''
    seq_len, hidden_size = 4096, 12288
    M = 14336
    expert_num = 8
    # parallel_configs = [[dp, ep, mp], ..., ...]
    # parallel_configs = [[2, 2, 8], [2, 2, 16], [4, 2, 16], [4, 2, 8], [4, 2, 4], [8, 4, 8]]
    parallel_configs = [[2, 2, 4]]
    for parallel_config in parallel_configs:
        dp = parallel_config[0]
        ep = parallel_config[1]
        mp = parallel_config[2]
        dp_moe = dp // ep
        capacity = 2*1*seq_len*1.1/expert_num # expert_chosen=2, batch_size=1, capacity_factor=1.1
        if capacity % mp != 0:
            multi_count = (capacity + 1) // mp
            capacity = (multi_count + 1) * mp
        x = Tensor(
            np.random.uniform(-3, 3, [dp_moe/dp_moe, expert_num, ep/ep, capacity, hidden_size]),
            dtype=mstype.float16
        )

        context.set_context(mode=context.GRAPH_MODE, device_target='Ascend')
        context.set_context(jit_config={"jit_level": "O0"}) # KBK模式
        context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", dataset_strategy="full_batch")
        D.init()

        net = AlltoAllAllGatherBatchMatMulWithoutSiLU(dp=dp, ep=ep, mp=mp, en=expert_num, M=M,
                                                      hidden_size=hidden_size, capacity=capacity)
        expect_out = net(x).asnumpy()

        context.set_context(ascend_config={"parallel_speed_up_json_path": "./parallel_speed_up_for_mc2.json"})
        mc2_net = AlltoAllAllGatherBatchMatMulWithoutSiLU(dp=dp, ep=ep, mp=mp, en=expert_num, M=M,
                                                          hidden_size=hidden_size, capacity=capacity)
        mc2_out = mc2_net(x).asnumpy()

        assert np.allclose(expect_out, mc2_out, 1e-2, 1e-2)

def test_all_to_all_all_gather_batchmatmul_with_silu():
    '''
    Feature: MC2 fusion
    Description: Test alltoall-allgather-batchmatmul fusion in forward
    Expectation: Run success
    '''
    seq_len, hidden_size = 4096, 12288
    M = 14336
    expert_num = 8
    # parallel_configs = [[dp, ep, mp], ..., ...]
    # parallel_configs = [[2, 2, 8], [2, 2, 16], [4, 2, 16], [4, 2, 8], [4, 2, 4], [8, 4, 8]]
    parallel_configs = [[2, 2, 4]]
    for parallel_config in parallel_configs:
        dp = parallel_config[0]
        ep = parallel_config[1]
        mp = parallel_config[2]
        dp_moe = dp // ep
        capacity = 2*1*seq_len*1.1/expert_num # expert_chosen=2, batch_size=1, capacity_factor=1.1
        if capacity % mp != 0:
            multi_count = (capacity + 1) // mp
            capacity = (multi_count + 1) * mp
        x = Tensor(
            np.random.uniform(-3, 3, [dp_moe/dp_moe, expert_num, ep/ep, capacity, hidden_size]),
            dtype=mstype.float16
        )

        context.set_context(mode=context.GRAPH_MODE, device_target='Ascend')
        context.set_context(jit_config={"jit_level": "O0"}) # KBK模式
        context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", dataset_strategy="full_batch")
        D.init()

        net_without_silu = AlltoAllAllGatherBatchMatMulWithoutSiLU(dp=dp, ep=ep, mp=mp, en=expert_num, M=M,
                                                                   hidden_size=hidden_size, capacity=capacity)
        net = AlltoAllAllGatherBatchMatMulWithSiLU(network=net_without_silu)
        expect_out = net(x).asnumpy()

        context.set_context(ascend_config={"parallel_speed_up_json_path": "./parallel_speed_up_for_mc2.json"})
        mc2_net_without_silu = AlltoAllAllGatherBatchMatMulWithoutSiLU(dp=dp, ep=ep, mp=mp, en=expert_num, M=M,
                                                                       hidden_size=hidden_size, capacity=capacity)
        mc2_net = AlltoAllAllGatherBatchMatMulWithSiLU(network=mc2_net_without_silu)
        mc2_out = mc2_net(x).asnumpy()

        assert np.allclose(expect_out, mc2_out, 1e-2, 1e-2)

def test_batchmatmul_reduce_scatter_all_to_all():
    '''
    Feature: MC2 fusion
    Description: Test batchmatmul-reducescatter-all2all fusion in forward
    Expectation: Run success
    '''
    seq_len, hidden_size = 4096, 12288
    M = 14336
    expert_num = 8
    # parallel_configs = [[dp, ep, mp], ..., ...]
    # parallel_configs = [[2, 2, 8], [2, 2, 16], [4, 2, 16], [4, 2, 8], [4, 2, 4], [8, 4, 8]]
    parallel_configs = [[2, 2, 4]]
    for parallel_config in parallel_configs:
        dp = parallel_config[0]
        ep = parallel_config[1]
        mp = parallel_config[2]
        dp_moe = dp // ep
        capacity = 2*1*seq_len*1.1/expert_num # expert_chosen=2, batch_size=1, capacity_factor=1.1
        if capacity % mp != 0:
            multi_count = (capacity + 1) // mp
            capacity = (multi_count + 1) * mp
        x = Tensor(
            np.random.uniform(-3, 3, [dp_moe/dp_moe, expert_num, ep/ep, capacity, hidden_size]),
            dtype=mstype.float16
        )

        context.set_context(mode=context.GRAPH_MODE, device_target='Ascend')
        context.set_context(jit_config={"jit_level": "O0"}) # KBK模式
        context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", dataset_strategy="full_batch")
        D.init()

        net = BatchMatMulReduceScatterAlltoAll(dp=dp, ep=ep, mp=mp, en=expert_num, M=M,
                                               hidden_size=hidden_size, capacity=capacity)
        expect_out = net(x).asnumpy()

        context.set_context(ascend_config={"parallel_speed_up_json_path": "./parallel_speed_up_for_mc2.json"})
        mc2_net = BatchMatMulReduceScatterAlltoAll(dp=dp, ep=ep, mp=mp, en=expert_num, M=M,
                                                   hidden_size=hidden_size, capacity=capacity)
        mc2_out = mc2_net(x).asnumpy()

        assert np.allclose(expect_out, mc2_out, 1e-2, 1e-2)
