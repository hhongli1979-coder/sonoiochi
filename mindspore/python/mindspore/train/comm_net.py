import hashlib

import mindspore.ops as ops
import mindspore.nn as nn
from mindspore.communication import init
from mindspore import context


class SendNet(nn.Cell):
    def __init__(self, key, step, pair_rank):
        super(SendNet, self).__init__()
        step = 5
        print(f"SendNet: {step}")
        self.depend = ops.Depend()
        send_tag = self._hash(step, 0, key)
        self.send = ops.operations._inner_ops.Send(sr_tag=send_tag, dest_rank=pair_rank, group="hccl_world_group")

    @staticmethod
    def _hash(step, target, weights_key):
        target = "tag" + str(step) + str(target) + str(weights_key)
        target_hash = hashlib.sha1(target.encode()).hexdigest()
        max_num_hash = 2 ** 31
        hash_res = int(int(target_hash, 16) % max_num_hash)
        return hash_res
    
    def construct(self, x):
        out = self.depend(x, self.send(x))
        return out


class RecvNet(nn.Cell):
    def __init__(self, key, shape, dtype, step, pair_rank):
        super(RecvNet, self).__init__()
        step = 5
        print(f"RecvNet: {step}")
        recv_tag = self._hash(step, 0, key)
        self.recv = ops.operations._inner_ops.Receive(
            sr_tag=recv_tag,
            src_rank=pair_rank,
            shape=shape,
            dtype=dtype,
            group="hccl_world_group"
        )

    @staticmethod
    def _hash(step, target, weights_key):
        target = "tag" + str(step) + str(target) + str(weights_key)
        target_hash = hashlib.sha1(target.encode()).hexdigest()
        max_num_hash = 2 ** 31
        hash_res = int(int(target_hash, 16) % max_num_hash)
        return hash_res
    
    def construct(self, x):
        out = self.recv(x)
        return out
