import numpy as np
import mindspore.common.dtype as mstype
import mindspore.nn as nn
from mindspore.ops import operations as P
import mindspore.communication.management as D
from mindspore import context


class AlltoAllAllGatherBatchMatmul(nn.Cell):
    def __init__(self, dp, ep, mp):
        super(AlltoAllAllGatherBatchMatmul, self).__init__()
        dp_moe = dp // ep
        self.stride_slice_ep_mp = P.StridedSlice().shard(((dp_moe, ep, 1, mp, 1),))
        self.stride_slice_ep = P.StridedSlice().shard(((dp_moe, ep, 1, 1, 1),))




def test_all_to_all_all_gather_batchmatmul():
    '''
    Feature: MC2 fusion
    Description: Test alltoall-allgather-batchmatmul fusion in forward
    Expectation: Run success
    '''
    model_index = 0
    model_name = ['mixtral', 'gpt2'][model_index]
    jit_level = ['O0', 'O2']
    seq_len, hidden_size = 4096, 12288
    dp = 2
    ep = 2
    mp = 8
    dp_moe = dp // ep
    expert_num = 8
    capacity = 10000000
    x = Tensor(np.random.uniform(-3, 3, [dp_moe/dp_moe, expert_num, ep/ep, capacity, hidden_size]), dtype=mstype.float16)

    context.set_context(mode=context.GRAPH_MODE, device_target='Ascend')
    context.set_context(jit_config={"jit_level": "O0"}) # KBK模式
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", dataset_strategy="full_batch")
    D.init()

    net = AlltoAllAllGatherBatchMatmul(dp=dp,
                                       ep=ep,
                                       mp=mp)
    expect_out = net(x).asnumpy()

    context.set_context(ascend_config={"parallel_speed_up_json_path": "./parallel_speed_up_for_mc2.json"})
    mc2_net = AlltoAllAllGatherBatchMatmul(dp=dp,
                                           ep=ep,
                                           mp=mp)
    mc2_out = mc2_net(x).asnumpy()

    assert np.allclose(expect_out, mc2_out, 1e-2, 1e-2)