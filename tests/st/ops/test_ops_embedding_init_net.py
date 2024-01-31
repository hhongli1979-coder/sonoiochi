from mindspore import nn, Tensor, ops
import mindspore as ms


class InitNet(nn.Cell):
    def __init__(self):
        super(InitNet, self).__init__()
        self.ps_ids_tensor = Tensor([0], ms.int32)
        self.es_op1 = ops.auto_generate.InitPartitionMap(partition_num=65537)
        self.es_op2 = ops.auto_generate.InitEmbeddingHashmap(
            bucket_size=100,
            value_total_len=30,
            embedding_dim=10,
            initializer_mode="random_uniform",
            seed=1024,
            seed2=1024,
        )
        self.depend = ops.Depend()

    def construct(self, x, z):
        es_op1 = self.es_op1(x, self.ps_ids_tensor)
        z = self.depend(z, es_op1)
        es_op2 = self.es_op2(z)
        return es_op2 + 1


def init_es_net_func():
    ps_num_tensor = Tensor(1, ms.int32)
    table_id_tensor = Tensor(1, ms.int32)
    init_net = InitNet()
    _ = init_net(ps_num_tensor, table_id_tensor)
