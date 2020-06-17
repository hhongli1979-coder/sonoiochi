import logging
import numpy as np
import mindspore.context as context
import mindspore.ops.composite as C
from mindspore import Tensor, Parameter
from mindspore.common.initializer import initializer
from mindspore.nn import Cell
from mindspore.ops import operations as P
from mindspore.nn.composite_ops import LambUpdateWithLR, LambNextMV
from mindspore.ops import functional as F
from mindspore.common import dtype as mstype

log = logging.getLogger("ME")
log.setLevel(level=logging.DEBUG)
context.set_context(mode=context.GRAPH_MODE, save_graphs=True,
                    enable_graph_kernel=True, device_target="Ascend")

class LambUpdateNet(Cell):
    def __init__(self,shape, x6):
        super(LambUpdateNet, self).__init__()
        self.lamb_update = LambUpdateWithLR()
        self.x6 = Parameter(x6, name='x6')

    def construct(self, x2, x3, x4, x5, gy, my):
        return self.lamb_update(x2, x3, x4, x5, self.x6, gy, my)

class LambUpdateNetTbe(Cell):
    def __init__(self):
        super(LambUpdateNetTbe, self).__init__()
        self.mul = P.Mul()
        self.sqrt = P.Sqrt()
        self.rsqrt = P.Rsqrt()
        self.square = P.Square()
        self.cast = P.Cast()
        self.reshape = P.Reshape()
        self.shape = P.Shape()
        self.pow = P.Pow()
        self.select = P.Select()
        self.greater = P.Greater()
        self.fill = P.Fill()
        self.dtype = P.DType()

    def construct(self, x1, x2, x3, x4, x5, x6, gy, se, my):
        trust_ratio = self.select(
            self.greater(x2, gy),
            self.select(self.greater(x1, gy), x2 / x3, se),
            se
        )
        trust_ratio = C.clip_by_value(trust_ratio, gy, my)
        update_with_lr = self.mul(self.mul(trust_ratio, x4), x5)
        next_param = x6 - self.reshape(update_with_lr, self.shape(x6))
        return next_param

class LambNextMVNet(Cell):
    def __init__(self, shape, i2, i5):
        super(LambNextMVNet, self).__init__()
        self.i2 = Parameter(i2, name='i2')
        self.i5 = Parameter(i5, name='i5')
        self.lamb_next = LambNextMV()

    def construct(self, i1, i3, i4, i6, i7, i8, i9, x0, x1, x2, x3):
        return self.lamb_next(i1, self.i2, i3, i4, self.i5, i6, i7, i8, i9, x0,
                              x1, x2, x3)

class LambNextMVNetTbe(Cell):
    def __init__(self):
        super(LambNextMVNetTbe, self).__init__()
        self.mul = P.Mul()
        self.sqrt = P.Sqrt()
        self.rsqrt = P.Rsqrt()
        self.square = P.Square()
        self.cast = P.Cast()
        self.reshape = P.Reshape
        self.pow = P.Pow()
        self.select = P.Select()

    def construct(self, i1, i2, i3, i4, i5, i6, i7, i8, i9, x0, x1, x2, x3):
        # x1: 1 - beta2     i1: g^2         x0: beta2
        # i2: v             i9: 1 - beta1   i4: g
        # i8: beta1         i5: m           i6: 1 - beta1^(gs + 1)
        # i3: 1 - beta2^(gs + 1)            x3: eps
        # x2: weight_decay_tensor           i7: param
        m_fp32 = self.cast(i5, mstype.float32)
        v_fp32 = self.cast(i2, mstype.float32)
        next_m = self.mul(i8, m_fp32) + self.mul(i9, i4)
        next_v = self.mul(x0, v_fp32) + self.mul(x1, i1)
        next_mm = next_m / i6
        next_vv = next_v / i3
        update = next_mm / (self.sqrt(next_vv) + x3)
        add3 = self.mul(next_mm, self.rsqrt(next_vv + x3)) + x2 * i7
        return add3, next_m, next_v, update


def tensor_all(*args):
    res = [Tensor(a) for a in args]
    return res

def test_composite_lamb_update_with_lr():
    shape = [1, 4096]
    oshape = [1]
    x1 = np.abs(np.random.normal(0, 1, oshape)).astype(np.float32)
    x2 = np.random.normal(0, 1, oshape).astype(np.float32)
    x3 = np.random.normal(0, 1, oshape).astype(np.float32)
    x4 = np.random.normal(0, 1, oshape).astype(np.float32)
    x5 = np.random.normal(0, 1, shape).astype(np.float32)
    x6 = np.random.normal(0, 1, shape).astype(np.float32)
    gy = np.random.normal(0, 1, oshape).astype(np.float32)
    se = np.ones(oshape).astype(np.float32)
    my = np.random.normal(0, 1, oshape).astype(np.float32)

    tx1, tx2, tx3, tx4, tx5, tx6, tgy, tse, tmy = tensor_all(
        x1, x2, x3, x4, x5, x6, gy, se, my)

    net = LambUpdateNet(shape, tx6)
    net1 = LambUpdateNetTbe()

    _ = net(tx2, tx3, tx4, tx5, tgy, tmy)
    tres = net1(tx1, tx2, tx3, tx4, tx5, tx6, tgy, tse, tmy)

    ares = net.x6.data.asnumpy().copy()

    print("=================LAMB UPDATE WITH LR====================")
    if not np.allclose(ares, tres.asnumpy()):
        print("Compare error!")
        print("x6 before:\n{}".formata(x6))
        print("white res:\n{}".format(ares)) # x6 will be inplace change
        print("tbe b res:\n{}".format(tres))
        return False
    print("Compare success!")
    print("========================================================")
    return True


def test_composite_lamb_next_mv():
    shape = [1, 16]
    i1 = np.random.normal(0, 1, shape).astype(np.float32)
    i2 = np.random.normal(0, 1, shape).astype(np.float32)
    i3 = np.random.normal(0, 1, shape).astype(np.float32)
    i4 = np.random.normal(0, 1, shape).astype(np.float32)
    i5 = np.random.normal(0, 1, shape).astype(np.float32)
    i6 = np.random.normal(0, 1, shape).astype(np.float32)
    i7 = np.random.normal(0, 1, shape).astype(np.float32)
    i8 = np.random.normal(0, 1, shape).astype(np.float32)
    i9 = np.random.normal(0, 1, shape).astype(np.float32)
    x0 = np.random.normal(0, 1, shape).astype(np.float32)
    x1 = np.random.normal(0, 1, shape).astype(np.float32)
    x2 = np.random.normal(0, 1, shape).astype(np.float32)
    x3 = np.ones(shape).astype(np.float32) * 0.00001

    ti1, ti2, ti3, ti4, ti5, ti6, ti7, ti8, ti9, tx0, tx1, tx2, tx3 = \
        tensor_all(i1, i2, i3, i4, i5, i6, i7, i8, i9, x0, x1, x2, x3)

    net = LambNextMVNet(shape, ti2, ti5)
    net1 = LambNextMVNetTbe()

    wa3, wup = net(ti1, ti3, ti4, ti6, ti7, ti8, ti9, tx0, tx1, tx2, tx3)
    ba3, ba0, ba1, bup = net1(ti1, ti2, ti3, ti4, ti5, ti6, ti7, ti8, ti9, tx0,
                              tx1, tx2, tx3)
    wi2 = net.i2.data.asnumpy().copy()
    wi5 = net.i5.data.asnumpy().copy()

    rtol = 0.005
    atol = 0.005

    wres = (wa3.asnumpy(), wi5, wi2, wup.asnumpy())
    bres = (ba3.asnumpy(), ba0.asnumpy(), ba1.asnumpy(), bup.asnumpy())
    cmp_res = list(map(lambda x, y: np.allclose(x, y, rtol, atol),
                       wres, bres))

    print("=================LAMB NEXT MV==================")
    if not all(cmp_res):
        print("Compare error, res is {}!".format(cmp_res))
        print("wa3:\n{}\nwi2:\n{}\nwi5:\n{}\nwup:\n{}".format(wa3, wi5, wi2, wup))
        print("ba3:\n{}\nbi2:\n{}\nbi5:\n{}\nbup:\n{}".format(ba3, ba0, ba1, bup))
        return False
    print("Compare success!")
    print("===============================================")
    return True

if __name__ == "__main__":
    a = test_composite_lamb_next_mv()
    b = test_composite_lamb_update_with_lr()
    print("===============================================\n"
          "compare next mv {}, compare update {}.\n"
          "===============================================\n".format(a, b))
