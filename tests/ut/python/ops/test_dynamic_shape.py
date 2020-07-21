from mindspore import Tensor, context
from mindspore import nn
from mindspore.ops import operations as P
from mindspore.ops import composite as C
from mindspore.common import dtype as mstype
from mindspore.ops import prim_attr_register, PrimitiveWithInfer
from mindspore.ops.primitive import support_dyn_shape

import numpy as np

context.set_context(mode=context.GRAPH_MODE, save_graphs=True)

@support_dyn_shape
class VirtualLossGrad(PrimitiveWithInfer):
    """ VirtualLossGrad definition """

    @prim_attr_register
    def __init__(self):
        """init VirtualLossGrad"""
        self.add_prim_attr('dynamic_shape', int(1))

    def __call__(self, x, out, dout):
        raise NotImplementedError

    def infer_shape(self, x_shape, out_shape, dout_shape):
        return x_shape

    def infer_dtype(self, x_dtype, out_dtype, dout_dtype):
        return x_dtype


@support_dyn_shape
class VirtualLoss(PrimitiveWithInfer):
    """ VirtualLoss definition """

    @prim_attr_register
    def __init__(self):
        """init VirtualLoss"""
        self.add_prim_attr('dynamic_shape', int(1))

    def __call__(self, x):
        raise NotImplementedError

    def get_bprop(self):
        loss_grad = VirtualLossGrad()

        def bprop(x, out, dout):
            dx = loss_grad(x, out, dout)
            return (dx,)

        return bprop

    def infer_shape(self, x_shape):
        return [1]

    def infer_dtype(self, x_dtype):
        return x_dtype


class NetUnique(nn.Cell):
    def __init__(self):
        super(NetUnique, self).__init__()
        self.relu = P.ReLU()
        self.unique = P.Unique()

    def construct(self, x):
        ids, _ = self.unique(x)
        # return self.relu(ids)
        return ids #self.relu(ids)

class NetWithLossUnique(nn.Cell):
    """ NetWithLossUnique definition """

    def __init__(self, network):
        super(NetWithLossUnique, self).__init__()
        self.loss = VirtualLoss()
        self.network = network

    def construct(self, x):
        predict = self.network(x)
        return self.loss(predict)

class GradWrapUnique(nn.Cell):
    """ GradWrapUnique definition """

    def __init__(self, network):
        super(GradWrapUnique, self).__init__()
        self.network = network

    def construct(self, x, sens):
        return C.grad_with_sens(self.network)(x, sens)

def test_unique_grad():
    net = GradWrapUnique(NetWithLossUnique(NetUnique()))
    x = Tensor(np.ones([3]))
    sens = Tensor(np.ones([2]))
    net(x, sens)


class EmbeddingLookupSparseNet3(nn.Cell):
    def __init__(self):
        super(EmbeddingLookupSparseNet3, self).__init__()
        self.unique = P.Unique()
        self.seg_sum = P.UnsortedSegmentSum()
        self.embedding_lookup = P.EmbeddingLookup()
        self.gather = P.GatherV2()
        self.num_segs = 2
        indices = [[0, 0], [0, 2], [1, 0], [1, 1], [2, 0], [4, 1]]
        indices = Tensor(np.array(indices), mstype.int32)
        values = Tensor(np.array([1, 2, 2, 0, 1, 2]), mstype.int32)
        dense_shp = Tensor(np.array([5, 3]), mstype.int32)
        self.sp_ids = (indices, values, dense_shp)
        self.offset = 0

    def construct(self, params):
        indices, ids, _ = self.sp_ids
        rows = indices[:, 0]
        ids, ids_idx = self.unique(ids)
        embeddings = self.embedding_lookup(params, ids, self.offset)
        embeddings1 = self.gather(embeddings, ids_idx, 0)
        embeddings2 = self.seg_sum(embeddings1, rows, self.num_segs)
        return embeddings2


def test_lookup_sparse_forward():
    params = Tensor(np.arange(32).reshape(8, -1), mstype.float32)
    net = EmbeddingLookupSparseNet3()
    net(params)


def test_lookup_sparse_grad_x():
    params = Tensor(np.arange(32).reshape(8, -1), mstype.float32)
    net = EmbeddingLookupSparseNet3()
    net = GradWrapUnique(NetWithLossUnique(net))
    sens = Tensor(np.ones([6, 4], dtype=np.float32))
    net(params, sens)
