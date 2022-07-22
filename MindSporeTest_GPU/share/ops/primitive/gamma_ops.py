import mindspore as ms
import numpy as np
from ...meta import MetaFactory
import mindspore.ops.composite as C
from mindspore import Tensor
from mindspore.nn import Cell
from ...utils import allclose_nparray
from ...meta import OpsFactory
from mindspore.common import set_seed


class Gamma(Cell, MetaFactory):

    def __init__(self, shape, alpha, beta, seed=0):
        super().__init__()
        MetaFactory.__init__(self)
        self.shape = shape
        self.alpha = alpha
        self.beta = beta
        self.seed = seed

    def construct(self):
        return C.gamma(shape=self.shape, alpha=self.alpha, beta=self.beta, seed=self.seed)


class GammaFactory(OpsFactory):

    def __init__(self, input_shape, alpha, beta, seed=0, dtype=np.float32, flag=False):
        super().__init__(dtype=dtype)
        self.flag = flag
        self.input_shape = input_shape
        self.seed = seed
        if self.flag:
            self.alpha_np = alpha
            self.beta_np = beta
        else:
            self.alpha_np = np.random.randint(low=1, high=10, size=alpha).astype(dtype)
            self.beta_np = np.random.randint(low=10, high=20, size=beta).astype(dtype)

    def forward_mindspore_impl(self):
        net = Gamma(self.input_shape, Tensor(self.alpha_np), Tensor(self.beta_np), self.seed)
        output = net()
        assert ms.issubclass_(output.dtype, ms.float32)
        return output.asnumpy()

    def forward_cmp(self):
        set_seed(self.seed)
        out_mindspore = self.forward_mindspore_impl()
        if (self.seed != 0):
            set_seed(self.seed)
            out_mindspore2 = self.forward_mindspore_impl()
            allclose_nparray(out_mindspore, out_mindspore2, self.loss, self.loss)
